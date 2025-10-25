# coding=UTF-8
from __future__ import absolute_import
from __future__ import division
import numpy as np
import torch
import torch.nn.functional as F
from code.data.feed_data import RelationEntityBatcher
from code.data.grapher import RelationEntityGrapher
import logging

logger = logging.getLogger(__name__)


class Episode(object):
    """Single episode for training/testing"""
    
    def __init__(self, graph, data, params):
        """
        初始化一个episode
        
        Args:
            graph: RelationEntityGrapher对象
            data: list of tuples, 批次数据
                  - 实体预测: [(e1, r, e2, t), ...]
                  - 关系预测: [(e1, query_r, e2, t, target_r), ...]
            params: 参数字典
        """
        self.grapher = graph
        self.batch_size = params['batch_size'] * params['num_rollouts']
        self.path_length = params['path_length']
        self.max_num_actions = params['max_num_actions']
        
        # Store entity embeddings for reward calculation
        self.entity_embeddings = params.get('entity_embeddings', None)
        self.device = params.get('device', 'cpu')
        
        # ========== ✅ 修改: 解析数据，支持双任务 ==========
        self.no_examples = len(data)
        self.start_entities = np.array([d[0] for d in data])
        self.end_entities = np.array([d[2] for d in data])
        self.query_relations = np.array([d[1] for d in data])
        self.query_times = np.array([d[3] for d in data])
        
        # 获取任务类型
        self.task_type = params.get('task_type', 'entity')
        
        # 关系预测任务需要额外的目标关系字段
        if len(data[0]) > 4:
            # 数据格式: (e1, query_r, e2, t, target_r)
            self.target_relations = np.array([d[4] for d in data])
            logger.debug(f"Episode initialized for RELATION prediction, batch_size={self.batch_size}")
        else:
            # 数据格式: (e1, r, e2, t)
            self.target_relations = None
            logger.debug(f"Episode initialized for ENTITY prediction, batch_size={self.batch_size}")
        # ========== 修改结束 ==========
        
        # Current state
        self.current_entities = np.copy(self.start_entities)
        self.current_times = np.copy(self.query_times)
        
        # Path tracking
        self.path = []
        self.path_times = []
        
        # ========== ✅ 新增: 存储所有正确答案 (用于 Filtered 评估) ==========
        self.all_answers = params.get('all_answers', {})
        
        # Initialize prev_action
        self.prev_action = None
    
    def __call__(self, action_indices):
        """
        ✅ 执行动作并更新状态
        
        Args:
            action_indices: numpy array of action indices
            
        Returns:
            new state dict
        """
        # 使用 action_indices 的实际长度
        actual_batch_size = len(action_indices)
        batch_indices = np.arange(actual_batch_size)
        
        # 获取 next_actions
        next_actions = self.grapher.return_next_actions(
            self.current_entities[:actual_batch_size],
            self.start_entities[:actual_batch_size],
            self.query_relations[:actual_batch_size],
            self.query_times[:actual_batch_size],
            self.current_times[:actual_batch_size],
            self.end_entities[:actual_batch_size],
            self.all_answers,
            last_step=(len(self.path) == self.path_length - 1),
            rollouts=actual_batch_size // len(np.unique(self.start_entities[:actual_batch_size]))
        )
        
        # 执行动作
        chosen_relations = next_actions[batch_indices, action_indices, 1]
        chosen_entities = next_actions[batch_indices, action_indices, 0]
        chosen_times = next_actions[batch_indices, action_indices, 2]
        
        # 更新状态
        self.current_entities[:actual_batch_size] = chosen_entities
        self.current_times[:actual_batch_size] = chosen_times
        
        # 记录路径
        self.path.append((chosen_relations, chosen_entities, chosen_times))
        
        # 保存 prev_action
        self.prev_action = np.column_stack([chosen_relations, chosen_entities, chosen_times])
        
        return self.get_state()
    
    def get_state(self):
        """
        ✅ 获取当前状态
        
        Returns:
            dict: {
                'next_relations': [batch_size, max_num_actions],
                'next_entities': [batch_size, max_num_actions],
                'next_times': [batch_size, max_num_actions],
                'current_entities': [batch_size]
            }
        """
        # 使用实际的数据大小
        actual_batch_size = len(self.current_entities)
        
        unique_start = np.unique(self.start_entities[:actual_batch_size])
        num_examples = len(unique_start)
        rollouts = actual_batch_size // num_examples if num_examples > 0 else 1
        
        next_actions = self.grapher.return_next_actions(
            self.current_entities[:actual_batch_size],
            self.start_entities[:actual_batch_size],
            self.query_relations[:actual_batch_size],
            self.query_times[:actual_batch_size],
            self.current_times[:actual_batch_size],
            self.end_entities[:actual_batch_size],
            self.all_answers,
            last_step=(len(self.path) == self.path_length - 1),
            rollouts=rollouts
        )
        
        return {
            'next_relations': next_actions[:, :, 1],
            'next_entities': next_actions[:, :, 0],
            'next_times': next_actions[:, :, 2],
            'current_entities': self.current_entities[:actual_batch_size]
        }
    
    def get_reward(self):
        """
        ✅ 改进的奖励函数: 添加基于嵌入相似度的中间奖励
        
        Returns:
            reward: [batch_size] numpy array
        """
        # 转换为 torch tensor
        current_entities = torch.tensor(
            self.current_entities, 
            dtype=torch.long, 
            device=self.device
        )
        end_entities = torch.tensor(
            self.end_entities, 
            dtype=torch.long, 
            device=self.device
        )
        
        # 原始的稀疏奖励 (到达目标 = 1, 否则 = 0)
        sparse_reward = (current_entities == end_entities).float()
        
        # ========== ✅ 新增: 基于嵌入相似度的中间奖励 ==========
        if self.entity_embeddings is not None and not torch.all(sparse_reward):
            try:
                # 确保 entity_embeddings 在正确的设备上
                if not isinstance(self.entity_embeddings, torch.Tensor):
                    entity_embeddings = torch.tensor(
                        self.entity_embeddings, 
                        dtype=torch.float32, 
                        device=self.device
                    )
                else:
                    entity_embeddings = self.entity_embeddings.to(self.device)
                
                # 获取当前实体和目标实体的嵌入
                current_emb = entity_embeddings[current_entities]  # [batch_size, emb_dim]
                target_emb = entity_embeddings[end_entities]       # [batch_size, emb_dim]
                
                # 计算余弦相似度
                similarity = F.cosine_similarity(current_emb, target_emb, dim=-1)  # [batch_size]
                
                # 将相似度映射到 [0, 0.5] 范围
                intermediate_reward = (similarity + 1.0) / 4.0  # 映射到 [0, 0.5]
                
                # 只在没有到达目标时使用中间奖励
                reward = torch.where(sparse_reward > 0, sparse_reward, intermediate_reward)
                
                # 记录日志
                if hasattr(self, 'reward_log_counter'):
                    self.reward_log_counter += 1
                else:
                    self.reward_log_counter = 0
                
                if self.reward_log_counter % 1000 == 0:
                    avg_sparse = sparse_reward.mean().item()
                    avg_intermediate = intermediate_reward.mean().item()
                    logger.debug(
                        f"Reward stats - Sparse: {avg_sparse:.4f}, "
                        f"Intermediate: {avg_intermediate:.4f}"
                    )
            
            except Exception as e:
                logger.warning(f"Failed to calculate intermediate reward: {e}")
                reward = sparse_reward
        else:
            reward = sparse_reward
        
        return reward.cpu().numpy()
    
    def get_query_relation(self):
        """Get query relations"""
        return self.query_relations
    
    def get_query_time(self):
        """Get query times"""
        return self.query_times
    
    def get_target(self):
        """
        ✅ 根据任务类型返回正确的目标
        
        Returns:
            targets: [batch_size] numpy array
        """
        if self.task_type == 'relation' and self.target_relations is not None:
            return self.target_relations
        return self.end_entities
    
    def get_final_predictions(self):
        """Get final predictions"""
        return self.current_entities
    
    def get_task_type(self):
        """Get current task type"""
        return self.task_type
    
    def get_target_entity(self):
        """
        ✅ 获取目标实体 (用于关系预测)
        
        Returns:
            target_entities: [batch_size] numpy array or None
        """
        if self.task_type == 'relation':
            return self.end_entities
        return None


class env(object):
    """Environment for reinforcement learning"""
    
    def __init__(self, params, mode='train'):
        """
        初始化环境
        
        Args:
            params: 参数字典
            mode: 'train', 'dev', 或 'test'
        """
        self.mode = mode
        self.params = params
        
        logger.info(f"Initializing environment for {mode} mode")
        
        # Load graph
        logger.info("Loading knowledge graph...")
        self.grapher = RelationEntityGrapher(
            params['data_input_dir'],
            params['relation_vocab'],
            params['entity_vocab'],
            params['time_vocab'],
            params['max_num_actions']
        )
        logger.info("Knowledge graph loaded successfully")
        
        # Load data batcher
        logger.info("Initializing data batcher...")
        self.batcher = RelationEntityBatcher(
            input_dir=params['data_input_dir'],
            mode=mode,
            batch_size=params['batch_size'],
            num_rollouts=params['num_rollouts'],
            entity_vocab=params['entity_vocab'],
            relation_vocab=params['relation_vocab'],
            time_vocab=params['time_vocab'],
            task_type=params.get('task_type', 'entity')
        )
        
        self.total_no_examples = self.batcher.total_no_examples
        logger.info(f"Data batcher initialized with {self.total_no_examples} total examples")
        
        # Store entity embeddings
        self.entity_embeddings = None
        self.device = params.get('device', 'cpu')
    
    def set_entity_embeddings(self, embeddings):
        """设置实体嵌入用于中间奖励计算"""
        self.entity_embeddings = embeddings
        self.params['entity_embeddings'] = embeddings
        logger.info(f"Entity embeddings set for intermediate reward calculation")
    
    def get_episodes(self):
        """
        ✅ 生成episode，支持双任务
        
        Yields:
            Episode objects
        """
        if self.mode == 'train':
            batch_generator = self.batcher.yield_next_batch_train()
        else:
            batch_generator = self.batcher.yield_next_batch_test()
        
        for data in batch_generator:
            episode_params = {
                'batch_size': self.params['batch_size'],
                'num_rollouts': self.params['num_rollouts'],
                'path_length': self.params['path_length'],
                'max_num_actions': self.params['max_num_actions'],
                'entity_embeddings': self.entity_embeddings,
                'device': self.device,
                'task_type': self.params.get('task_type', 'entity'),
                'all_answers': self.params.get('all_answers_dict', {})
            }
            
            yield Episode(self.grapher, data, episode_params)
