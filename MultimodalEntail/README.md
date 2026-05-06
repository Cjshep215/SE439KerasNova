# Multimodal Entailment

URL: https://keras.io/examples/nlp/multimodal_entailment/

## Environment Setup (Nova)
### Creating Virtual Environment
```bash 
!python -m venv /work/classtmp/cjshep/venv/MultiEntail
!source /work/classtmp/cjshep/venv/MultiEntail/bin/activate
```
### Installing Packages
```bash
!pip --no-cache-dir install tensorflow_text keras numpy matplotlib scikit-learn scikit-image pandas jax keras_hub pydot
```

## Download Dataset
```bash
!wget https://github.com/sayakpaul/Multimodal-Entailment-Baseline/releases/download/v1.0.0/tweet_images.tar.gz
```

## Run Model Using Slurm
```bash
!sbatch entail.sh
```