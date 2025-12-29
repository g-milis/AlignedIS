srun --partition=cbcb-heng --account=cbcb-heng --qos=high --time=24:00:00 \
    --mem=128G --gres=gpu:rtxa6000:1 \
    /nfshomes/milis/miniconda3/envs/spiritlm_test/bin/python \
    models/reconstruction.py \
    --audio_dir /fs/nexus-scratch/milis/data/LibriSpeech/dev-clean/ \
    --model spiritlm \
    --output_dir results/rcc_reconstructions/spiritlm \
    --nsamples 2
