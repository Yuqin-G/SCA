import random
import argparse
import wandb
from tqdm import tqdm
from datetime import datetime
from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils_sca import accumulate_new1, EntropyBasedMemoryBank

import clip
from utils import *

import open_clip

def get_arguments():
    """Get arguments of the test-time adaptation."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', dest='config', required=True, help='settings on specific dataset in yaml format.')
    parser.add_argument('--wandb-log', dest='wandb', action='store_true', help='Whether you want to log to wandb. Include this flag to enable logging.')
    parser.add_argument('--datasets', dest='datasets', type=str, required=True, help="Datasets to process, separated by a slash (/). Example: I/A/V/R/S")
    parser.add_argument('--data-root', dest='data_root', type=str, default='/home/gzh/data/', help='Path to the datasets directory. Default is ../data/')
    parser.add_argument('--backbone', dest='backbone', type=str, choices=['RN50', 'ViT-B/16', 'SigLIP', 'OpenCLIP'], required=True, help='CLIP model backbone to use: RN50 or ViT-B/16.')
    parser.add_argument('--coop', dest='coop', action='store_true', help='Whether you want to use CoOp weights for initialization.')
    args = parser.parse_args()

    return args

def run_test_sca(loader, clip_weights, clip_model,image_features_load=None, targets=None, seed=None, args=None):   
    with torch.no_grad():
        clip_weights_global = clip_weights.clone()
        
        correct_top1_lp = 0
        pred_list = []

        shot_capacity = 3 
        ridge = args.sca.ridge
        M = clip_weights.shape[0]
        memory_bank = EntropyBasedMemoryBank(M, shot_capacity, clip_weights_global.shape[1]) 

        true_labels = []
        pred_list = []

        # torch.manual_seed(seed)
        # idx = torch.randperm(image_features_load.shape[0])
        # image_features_load = image_features_load[idx]
        # targets = targets[idx]
        # image_features_load = image_features_load.float()
        # clip_weights = clip_weights.float()
        # clip_logit = 100. * image_features_load.cuda() @ clip_weights.cuda()

        # for i in tqdm(range(len(image_features_load)), desc='Processed test images: '):
        # for i, (images, target) in enumerate(tqdm(loader, desc='Processed test images: ')):
        for i, (images, target) in enumerate(loader):
            image_features_x, zs_logit, entropy, prob_map, pred = get_clip_logits(images, clip_model, clip_weights)
            # zs_logit = 100. * image_features_x.cuda() @ clip_weights.cuda()
            # zs_logit = clip_logit[i].unsqueeze(0)
            true_labels.append(target[0].item()) 
            zs_logit = zs_logit.float()
            zs_probs = zs_logit.softmax(-1).cuda()
            zs_entropy = - torch.sum(torch.log(zs_probs+1e-9)*zs_probs, dim = -1)
            logit = accumulate_new1(image_features_x[0].unsqueeze(0), zs_logit.mean(axis=0).unsqueeze(0), memory_bank, ridge=ridge, true_labels=target[0], args=args) # (bs, num_class)
            cc = 1 / -args.sca.beta if args.sca.sharp else 1 
            logit = logit * cc
            probs = logit.softmax(-1).cuda()
            entropy = - torch.sum(torch.log(probs+1e-9)*probs, dim = -1)
            if (zs_entropy.shape[0] > 1):
                entropy = torch.mean(entropy)
                zs_entropy = torch.mean(zs_entropy)

            combine_entropy = torch.tensor([entropy.item(), zs_entropy.item()])
            coeff = F.softmax(combine_entropy * args.sca.beta, dim = -1)
            alpha = coeff[0]

            final_logit = alpha * logit + (1 - alpha) * zs_logit
            # final_logit = alpha * F.softmax(logit, dim=-1) + (1 - alpha) * F.softmax(zs_logit, dim=-1)
            final_logit = final_logit.mean(axis=0)

            k = 1
            _, top_indices = torch.topk(final_logit, k, dim=-1)
            pred = top_indices[0]
            pred_list.append(pred.cpu().item())
            target = target[0].item()
            correct_top1_lp += (pred == target).sum().item()

        num_samples = i
        print(num_samples)
        accuracy_lp = (correct_top1_lp / num_samples) * 100

        print(f"Accuracy 1 :      {accuracy_lp:.4f}%")
        print("*" * 40)

    return accuracy_lp

def main():
    args = get_arguments()
    config_path = args.config


    # Initialize CLIP model
    if args.backbone == 'RN50' or args.backbone == 'ViT-B/16':
        clip_model, preprocess = clip.load(args.backbone)
    elif args.backbone == 'SigLIP':
        clip_model, preprocess = create_model_from_pretrained('hf-hub:timm/ViT-SO400M-14-SigLIP')
    elif args.backbone == 'OpenCLIP':
        clip_model, _, preprocess = open_clip.create_model_and_transforms('hf-hub:laion/CLIP-ViT-L-14-laion2B-s32B-b82K')
        clip_model = clip_model.to('cuda')

    if args.wandb:
        date = datetime.now().strftime("%b%d_%H-%M-%S")
        group_name = f"{args.backbone}_{args.datasets}_{date}"
    
    datasets = args.datasets.split('/')
    for dataset_name in datasets:

        # sd = args.seed
        sd = 0
        random.seed(sd)
        torch.manual_seed(sd)
        print(f"Processing {dataset_name} dataset.")
        
        cfg = get_config_file(config_path, dataset_name)
        print("\nRunning dataset configurations:")
        print(cfg, "\n")
        print(args.coop)
        print(args.backbone)
        
        args.sca = argparse.Namespace(**cfg['sca'])

        if (args.backbone == 'RN50'):
            args.sca.sharp = True
            args.sca.ridge = 1e5
        
        test_loader, classnames, template, cupl_path = build_test_data_loader(dataset_name, args.data_root, preprocess)
        clip_weights = clip_classifier(classnames, template, cupl_path, clip_model, args.coop, args.backbone)

        if args.wandb:
            run_name = f"{dataset_name}"
            run = wandb.init(project="SAVE", config=cfg, group=group_name, name=run_name)

        acc = run_test_sca(test_loader, clip_weights, clip_model, args=args)
        # acc = run_test_sca(test_loader, clip_weights, image_features_load=image_features, targets=targets, args=args)

        if args.wandb:
            wandb.log({f"{dataset_name}": acc})
            run.finish()

if __name__ == "__main__":
    main()