# Text Classification From Scratch

URL: https://keras.io/examples/nlp/text_classification_from_scratch/

## Environment Setup (Nova)
### Creating Virtual Environment
```bash 
!python -m venv /work/classtmp/cjshep/venv/TextClass
!source /work/classtmp/cjshep/venv/TextClass/bin/activate
```
### Installing Packages
```bash
!pip --no-cache-dir install numpy tensorflow keras
```

## Download Dataset
```bash
!curl -O https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz
!tar -xf aclImdb_v1.tar.gz
# Keep only positive and negative
!rm -r aclImdb/train/unsup
```

## Run Model Using Slurm
```bash
!sbatch textclass.sh
```