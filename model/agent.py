# coding=UTF-8
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Agent(nn.Module):
    def __init__(self, params):
        super(Agent, self).__init__()
        
        # ========== 新增: 任务类型 ==========
        self.task_type = params.get('task_type', 'entity')
        
        self.action_vocab_size = len(params['relation_vocab'])
        self.entity_vocab_size = len(params['entity_vocab'])
        self.time_vocab_size = len(params['time_vocab'])
        self.embedding_size = params['embedding_size']
        self.hidden_size = params['hidden_size']
        self.ePAD = params['entity_vocab']['PAD']
        self.rPAD = params['relation_vocab']['PAD']
        
        self.train_entities = params['train_entity_embeddings']
        self.train_relations = params['train_relation_embeddings']
        
        self.num_rollouts = params['num_rollouts']
        self.test_rollouts = params['test_rollouts']
        self.LSTM_Layers = params['LSTM_layers']
        self.batch_size = params['batch_size'] * params['num_rollouts']
        
        self.entity_embedding_size = self.embedding_size
        self.use_entity_embeddings = params['use_entity_embeddings']
        
        if self.use_entity_embeddings:
            self.m = 4 + 2
        else:
            self.m = 2 + 2
        
        # ========== Embedding tables (共享) ==========
        if params['use_entity_embeddings']:
            self.entity_lookup_table = nn.Embedding(
                self.entity_vocab_size, 
                2 * self.entity_embedding_size
            )
            nn.init.xavier_normal_(self.entity_lookup_table.weight)
        else:
            self.entity_lookup_table = nn.Embedding(
                self.entity_vocab_size, 
                2 * self.entity_embedding_size
            )
            nn.init.zeros_(self.entity_lookup_table.weight)
        
        self.entity_lookup_table.weight.requires_grad = self.train_entities
        
        self.relation_lookup_table = nn.Embedding(
            self.action_vocab_size, 
            2 * self.embedding_size
        )
        nn.init.xavier_normal_(self.relation_lookup_table.weight)
        self.relation_lookup_table.weight.requires_grad = self.train_relations
        
        self.time_lookup_table = nn.Embedding(
            self.time_vocab_size, 
            2 * self.entity_embedding_size
        )
        nn.init.xavier_normal_(self.time_lookup_table.weight)
        self.time_lookup_table.weight.requires_grad = self.train_entities
        
        # ========== LSTM (共享) ==========
        self.policy_step = nn.LSTM(
            input_size=self.m * self.embedding_size,
            hidden_size=self.m * self.hidden_size,
            num_layers=self.LSTM_Layers,
            batch_first=True
        )
        
        # ========== 实体预测输出头 (原有) ==========
        if self.use_entity_embeddings:
            policy_input_dim = (self.m * self.hidden_size +
                            2 * self.entity_embedding_size +
                            2 * self.embedding_size +
                            2 * self.entity_embedding_size)
        else:
            policy_input_dim = (self.m * self.hidden_size +
                            2 * self.embedding_size +
                            2 * self.entity_embedding_size)

        self.entity_policy_mlp = nn.Linear(
            policy_input_dim,
            self.m * self.embedding_size
        )
        
        # ========== 新增: 关系预测输出头 ==========
        if self.task_type in ['relation', 'both']:
            self.relation_policy_mlp = nn.Linear(
                policy_input_dim,
                self.m * self.embedding_size
            )
        
        # Dummy start relation
        self.dummy_start_label = params['relation_vocab']['DUMMY_START_RELATION']
    
    def get_mem_shape(self):
        return (self.LSTM_Layers, 2, None, self.m * self.hidden_size)
    
    def initialize_embeddings(self, entity_emb=None, relation_emb=None, time_emb=None):
        """Initialize embeddings from pretrained weights"""
        if entity_emb is not None:
            self.entity_lookup_table.weight.data.copy_(torch.from_numpy(entity_emb))
        if relation_emb is not None:
            self.relation_lookup_table.weight.data.copy_(torch.from_numpy(relation_emb))
        if time_emb is not None:
            self.time_lookup_table.weight.data.copy_(torch.from_numpy(time_emb))
    
    def action_encoder(self, next_relations, next_entities, next_times):
        """Encode actions (relation, entity, time) into embeddings"""
        relation_embedding = self.relation_lookup_table(next_relations)
        entity_embedding = self.entity_lookup_table(next_entities)
        time_embedding = self.time_lookup_table(next_times)
        
        if self.use_entity_embeddings:
            action_embedding = torch.cat([relation_embedding, entity_embedding], dim=-1)
        else:
            action_embedding = relation_embedding
        action_embedding = torch.cat([action_embedding, time_embedding], dim=-1)
        
        return action_embedding
    
    def step(self, next_relations, next_entities, next_times, prev_state, 
            prev_relation, prev_time, query_embedding, query_time,
            current_entities, label_action, range_arr, first_step_of_test,
            task_type=None, target_entity=None):  # ✅ 新增 target_entity
        """
        Single step of the agent (支持双任务)
        
        新增参数:
            task_type: 'entity' 或 'relation'
            target_entity: 关系预测时的目标实体
        """
        if task_type is None:
            task_type = self.task_type
        
        # ========== 1. Encode previous action ==========
        prev_action_embedding = self.action_encoder(
            prev_relation.unsqueeze(1),
            current_entities.unsqueeze(1),
            prev_time.unsqueeze(1)
        ).squeeze(1)
        
        # ========== 2. LSTM step ==========
        prev_action_embedding = prev_action_embedding.unsqueeze(1)
        output, new_state = self.policy_step(prev_action_embedding, prev_state)
        output = output.squeeze(1)
        
        # ========== 3. Get current entity embedding ==========
        prev_entity = self.entity_lookup_table(current_entities)
        
        # ========== 4. Concatenate state ==========
        if self.use_entity_embeddings:
            state = torch.cat([output, prev_entity], dim=-1)
        else:
            state = output
        
        # ========== 5. Encode candidate actions ==========
        candidate_action_embeddings = self.action_encoder(
            next_relations, next_entities, next_times
        )
        
        # ========== 6. Concatenate with query and time ==========
        query_time_emb = self.time_lookup_table(query_time)
        
        # ✅ 关键修改: 关系预测时使用目标实体
        if task_type == 'relation' and target_entity is not None:
            target_entity_emb = self.entity_lookup_table(target_entity)
            state_query_concat = torch.cat([state, target_entity_emb], dim=-1)
        else:
            state_query_concat = torch.cat([state, query_embedding], dim=-1)
        
        state_query_time_concat = torch.cat([state_query_concat, query_time_emb], dim=-1)
        
        # ========== 7. 根据任务选择输出头 ==========
        if task_type == 'entity':
            policy_output = F.relu(self.entity_policy_mlp(state_query_time_concat))
            pad_mask = (next_relations == self.rPAD)
        
        elif task_type == 'relation':
            policy_output = F.relu(self.relation_policy_mlp(state_query_time_concat))
            pad_mask = (next_relations == self.rPAD)
        
        else:
            raise ValueError(f"Unknown task_type: {task_type}")
        
        # ========== 8. Calculate scores ==========
        policy_output_expanded = policy_output.unsqueeze(1)
        prelim_scores = torch.sum(
            candidate_action_embeddings * policy_output_expanded, 
            dim=2
        )
        
        # ========== 9. Mask padding ==========
        scores = prelim_scores.masked_fill(pad_mask, -1e9)
        
        # ========== 10. Sample action ==========
        action_dist = torch.distributions.Categorical(logits=scores)
        action = action_dist.sample()
        
        # ========== 11. Calculate loss ==========
        if label_action is None or label_action.size(0) != scores.size(0):
            loss = -action_dist.log_prob(action)
        else:
            loss = F.cross_entropy(scores, label_action, reduction='none')
        
        # ========== 12. Get chosen relation and time ==========
        batch_indices = torch.arange(next_relations.size(0), device=next_relations.device)
        chosen_relation = next_relations[batch_indices, action]
        chosen_time = next_times[batch_indices, action]
        
        return loss, new_state, F.log_softmax(scores, dim=-1), action, chosen_relation, chosen_time

    def forward(self, candidate_relation_sequence, candidate_entity_sequence, 
                candidate_time_sequence, current_entities, path_label, 
                query_relation, query_time, range_arr, first_step_of_test, 
                T=3, task_type=None, target_entity=None):  # ✅ 新增 target_entity
        """
        Unroll the agent for T steps (支持双任务)
        
        新增参数:
            task_type: 'entity' 或 'relation'
            target_entity: 关系预测时的目标实体
        """
        if task_type is None:
            task_type = self.task_type
        
        batch_size = query_relation.size(0)
        device = query_relation.device
        
        # ========== Initialize ==========
        query_embedding = self.relation_lookup_table(query_relation)
        
        # Initial LSTM state
        h0 = torch.zeros(
            self.LSTM_Layers, batch_size, self.m * self.hidden_size, 
            device=device
        )
        c0 = torch.zeros(
            self.LSTM_Layers, batch_size, self.m * self.hidden_size, 
            device=device
        )
        state = (h0, c0)
        
        # Dummy start
        prev_relation = torch.ones(batch_size, dtype=torch.long, device=device) * self.dummy_start_label
        prev_time = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        all_loss = []
        all_logits = []
        action_idx = []
        
        # ========== Unroll for T steps ==========
        for t in range(T):
            next_possible_relations = candidate_relation_sequence[t]
            next_possible_entities = candidate_entity_sequence[t]
            next_possible_times = candidate_time_sequence[t]
            current_entities_t = current_entities[t]
            path_label_t = path_label[t]
            
            loss, state, logits, idx, chosen_relation, chosen_time = self.step(
                next_possible_relations,
                next_possible_entities,
                next_possible_times,
                state,
                prev_relation,
                prev_time,
                query_embedding,
                query_time,
                current_entities_t,
                label_action=path_label_t,
                range_arr=range_arr,
                first_step_of_test=first_step_of_test,
                task_type=task_type,
                target_entity=target_entity  # ✅ 传递 target_entity
            )
            
            all_loss.append(loss)
            all_logits.append(logits)
            action_idx.append(idx)
            
            prev_relation = chosen_relation
            prev_time = chosen_time
        
        return all_loss, all_logits, action_idx
