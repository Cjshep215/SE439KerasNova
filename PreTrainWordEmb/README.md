# Pre-Trained Word Embeddings

URL: https://keras.io/examples/nlp/pretrained_word_embeddings/

## Environment Setup (Nova)
### Creating Virtual Environment
```bash 
!python -m venv /work/classtmp/cjshep/venv/WordEmb
!source /work/classtmp/cjshep/venv/WordEmb/bin/activate
```
### Installing Packages
```bash
!pip --no-cache-dir install numpy tensorflow keras
```

## Download Dataset
```bash
# Dataset
!curl -O http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-20/www/data/news20.tar.gz
!tar -xzf news20.tar.gz
# Word Embeddings
!wget https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip
!unzip -q glove.6B.zip
```

## Run Model Using Slurm
```bash
!sbatch textclass.sh
```