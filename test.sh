CUDA_VISIBLE_DEVICES=0 python main_sca.py --config configs --backbone ViT-B/16 --datasets I/A/V/R/S
CUDA_VISIBLE_DEVICES=1 python main_sca.py --config configs --backbone RN50 --datasets I/A/V/R/S
CUDA_VISIBLE_DEVICES=2 python main_sca.py --config configs --backbone ViT-B/16 --datasets fgvc/caltech101/stanford_cars/dtd/eurosat/oxford_flowers/food101/oxford_pets/sun397/ucf101
CUDA_VISIBLE_DEVICES=3 python main_sca.py --config configs --backbone RN50 --datasets fgvc/caltech101/stanford_cars/dtd/eurosat/oxford_flowers/food101/oxford_pets/sun397/ucf101