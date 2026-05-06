# Collaborative Filtering for Movie Recommendations

URL: https://keras.io/examples/structured_data/collaborative_filtering_movielens/

## Environment Setup (Nova)
### Creating Virtual Environment
```bash 
!python -m venv /work/classtmp/cjshep/venv/MovieRec
!source /work/classtmp/cjshep/venv/MovieRec/bin/activate
```
### Installing Packages
```bash
!pip --no-cache-dir install keras matplotlib numpy pandas tensorflow
```

## Download Dataset
```bash
!mkdir data && cd data
!wget http://files.grouplens.org/datasets/movielens/ml-latest-small.zip
!unzip ml-latest-small.zip
```

## Run Model Using Slurm
```bash
!sbatch movierec.sh
```