data_path=/home/luotian/data/CoeDesign/data/unimol_data/data_task1
save_dir=/home/luotian/data/CoeDesign/checkpoints/1116_unimol_finetune_pair_encoder

rm $save_dir -rf

mkdir -p $save_dir

MASTER_PORT=10086
MASTER_IP=127.0.0.1
n_gpu=1
export CUDA_VISIBLE_DEVICES=7
lr=5e-4
warmup=0.1
epoch=100
batch_size=18
dropout=0.1
update_freq=1
dist_threshold=8.0
recycling=1

echo "MASTER_IP" $MASTER_IP
echo "MASTER_PORT" $MASTER_PORT
echo "n_gpu per node" $n_gpu

cp $0 $save_dir

torchrun --nproc_per_node=$n_gpu --master_port=$MASTER_PORT $(which unicore-train) \
    --num-workers 8 --ddp-backend=c10d \
    --user-dir /home/luotian/CoeDesign/unimol/unimol $data_path \
    --train-subset valid --valid-subset valid \
    --task docking_pose_v2 --loss docking_pose_v2 --arch docking_pose_v2 \
    --optimizer adam --adam-betas '(0.9, 0.99)' --adam-eps 1e-6 --clip-norm 1.0 \
    --lr-scheduler polynomial_decay --lr $lr --warmup-ratio $warmup --max-epoch $epoch --batch-size $batch_size \
    --mol-pooler-dropout $dropout --pocket-pooler-dropout $dropout \
    --update-freq $update_freq --seed 42 \
    --fp16 --fp16-init-scale 4 --fp16-scale-window 256 \
    --tensorboard-logdir $save_dir/tsb \
    --log-interval 10 --log-format simple \
    --validate-interval 1 --keep-last-epochs 10 \
    --best-checkpoint-metric valid_loss --patience 2000 --all-gather-list-size 1024000 \
    --dist-threshold $dist_threshold --recycling $recycling \
    --save-dir $save_dir \
    --find-unused-parameters \
    --required-batch-size-multiple 1 \
    --activate-edit-site \
    --activate-edit-direction \
    --activate-edit-frag \
    --max-seq-len 1024 \
    --finetune-pair-encoder
