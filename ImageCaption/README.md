# Image Captioning

URL: https://keras.io/examples/vision/image_captioning/

## Environment Setup (Nova)
### Creating Virtual Environment
```bash 
!python -m venv /work/classtmp/cjshep/venv/ImageClass
!source /work/classtmp/cjshep/venv/ImageClass/bin/activate
```
### Installing Packages
```bash
!pip --no-cache-dir install numpy tensorflow keras matplotlib
```

## Download Dataset
```bash
!wget -q https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip
!wget -q https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip
!unzip -qq Flickr8k_Dataset.zip
!unzip -qq Flickr8k_text.zip
!rm Flickr8k_Dataset.zip Flickr8k_text.zip
```

## Run Model Using Slurm
```bash
!sbatch caption.sh
```