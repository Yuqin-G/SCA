import torch
import torch.nn.functional as F
import numpy as np
import copy

def calculate_entropy(logits):
    logits = logits.float()
    exp_logits = torch.exp(logits)
    probs = exp_logits / torch.sum(exp_logits, dim=-1, keepdims=True)
    epsilon = 1e-9
    probs = probs + epsilon
    entropy = -torch.sum(probs * torch.log(probs), dim=-1)
    return entropy

def topk_normalize(probs, k):
    topk_values, topk_indices = torch.topk(probs, k)
    mask = torch.zeros_like(probs)
    if probs.dim() == 1:
        mask[topk_indices] = topk_values
    elif probs.dim() == 2:
        batch_indices = torch.arange(probs.size(0)).unsqueeze(1).expand_as(topk_indices)
        mask[batch_indices, topk_indices] = topk_values
    return mask / mask.sum(dim=-1, keepdim=True)

def accumulate_new1(image_features, zs_logit, memory_bank, ridge = 1e4, only_accumulate = False, true_labels=None, bool=False, args=None):
    zs_prob = zs_logit.softmax(-1)
    zs_entropy = - torch.sum(torch.log(zs_prob+1e-9)*zs_prob, dim = -1)
    p_label = torch.argmax(zs_logit, dim = -1)

    conf_thr1 = (1 - zs_prob.max(dim=1).values) * args.sca.tau + zs_prob.max(dim=1).values
    sorted_prob, indices = torch.sort(zs_prob, dim=-1, descending=True)
    cum_prob = torch.cumsum(sorted_prob, dim=-1)
    thr = float(conf_thr1)
    first_mask = torch.zeros_like(cum_prob, dtype=torch.bool)
    first_mask[:, 0] = True
    exceeds = cum_prob > thr
    shifted_exceeds = torch.cat(
        [torch.zeros_like(exceeds[:, :1]), exceeds[:, :-1]], dim=1
    )
    last_mask = (~shifted_exceeds) & exceeds
    candidate_mask = (cum_prob <= thr) | last_mask | (exceeds & first_mask)
    rows = torch.arange(candidate_mask.size(0)).unsqueeze(-1)
    mask = candidate_mask[rows, indices.sort(dim=-1).indices]
    masked_probs = mask * zs_prob
    epsilon = 1e-9
    log_masked_probs = torch.log(masked_probs + epsilon)
    log_masked_probs = torch.where(mask, log_masked_probs, torch.tensor(-1e9).to(log_masked_probs.device))
    probs = F.softmax(log_masked_probs, dim=-1) * mask

    logit = memory_bank.get_memory2(image_features, probs, ridge, bool=bool)
    return logit

class EntropyBasedMemoryBank:
    def __init__(self, feature_dim, capacity, num_classes):
        self.feature_dim = feature_dim
        self.capacity = capacity
        self.num_classes = num_classes
        self.W = None
        self.updated_positions = []
        self.index = 0
        self.memory_bank = torch.zeros(feature_dim, capacity, num_classes).cpu()
        self.memory_bank_real = torch.zeros(num_classes).cpu()

        self.entropy_values = torch.full((capacity, num_classes), float('inf'))
        self.probs_values = torch.full((capacity, num_classes), float('inf'))
        self.true_labels = torch.full((self.capacity, self.num_classes), -1)

        self.P = torch.zeros(self.num_classes, self.feature_dim).cuda()
        self.G = torch.zeros(self.feature_dim, self.feature_dim).cuda() 
    
    def show_real_counts(self):
        print(self.memory_bank_real)

    def get_sample_count(self, index=False):
        if (index == True):
            return self.index
        non_empty_count = torch.sum(~torch.isinf(self.entropy_values)).item()
        return non_empty_count

    def show_class_counts(self):
        counts = torch.zeros(self.num_classes)
        for i in range(self.num_classes):
            counts[i] = torch.sum(~torch.isinf(self.entropy_values[:, i]))
        for i in range(self.num_classes):
            print(f"{int(counts[i])}", end=" ")
        print()
        return counts
    
    def compare_true_labels(self):
        for i in range(self.num_classes):
            print(f"{self.true_labels[:, i]}")

    def update1(self, image_features, p_labels, entropy, true_labels=None):
        with torch.no_grad():
            batch_size = image_features.size(0)
            for i in range(batch_size):

                feature = image_features[i]
                label = int(p_labels[i])
                sample_entropy = entropy[i]
                
                class_entropies = self.entropy_values[:, label]
                max_entropy, max_idx = torch.max(class_entropies, dim=0)
                if torch.isinf(max_entropy) or sample_entropy < max_entropy:
                    self.prev_feature = self.memory_bank[:, max_idx, label].clone()
                    self.prev_entropy = self.entropy_values[max_idx, label].clone()
                    
                    self.memory_bank[:, max_idx, label] = feature
                    self.entropy_values[max_idx, label] = sample_entropy
                    
                    if true_labels is not None:
                        self.true_labels[max_idx, label] = int(true_labels)
                        
                    self.updated_positions.append([max_idx, label])

    def update(self, image_feature, p_label, entropy):
        label = int(p_label)
        sample_entropy = entropy

        class_entropies = self.entropy_values[:, label]
        max_entropy, max_idx = torch.max(class_entropies, dim=0)
        
        if torch.isinf(max_entropy) or sample_entropy <= max_entropy:
            self.memory_bank[:, max_idx, label] = image_feature
            self.entropy_values[max_idx, label] = sample_entropy

    def get_memory2(self, image_features, probs, ridge = 1e4, bool=False):
        if (bool == True):
            identity = torch.eye(self.G.shape[0], device=self.G.device)
            W = torch.linalg.solve(self.G + ridge * identity, self.P.T)
            logit = F.normalize(image_features.float(), p=2, dim=0) @ F.normalize(W, p=2, dim=0)
            self.W = W
            self.index += 1
            del identity, W
            torch.cuda.empty_cache()
            return logit
        with torch.no_grad():
            image_features = image_features.float().cuda()
            self.G += (image_features.T @ image_features) / image_features.shape[0]
            self.P += (image_features[:, None, :] * probs[:, :, None]).mean(axis=0)
            identity = torch.eye(self.G.shape[0], device=self.G.device)
            W = torch.linalg.solve(self.G + ridge * identity, self.P.T)
            logit = F.normalize(image_features.float(), p=2, dim=0) @ F.normalize(W, p=2, dim=0)
            self.W = W
            self.index += 1
            del identity, W
            torch.cuda.empty_cache()

        return logit

    def reset(self):
        self.P = torch.zeros(self.num_classes, self.feature_dim).cuda()
        self.G = torch.zeros(self.feature_dim, self.feature_dim).cuda()