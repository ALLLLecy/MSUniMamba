CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch \
--nproc_per_node=8 --master_port=29988 train.py  --tcp_port 29988  --launcher pytorch  \
--cfg_file ./cfgs/scatter_models/scatter_with_sparse_models_dim128.yaml \
--extra_tag scatter_with_sparse_models_dim128 \
--output_dir /data/zhanghongfei/MSUniMamba \
--batch_size 16 --epochs 36 --max_ckpt_save_num 6 --workers 4 --sync_bn --fix_random_seed
