#!/bin/bash

# Copy/paste this job script into a text file and submit with the command:
#    sbatch movierec.sh
# Job standard output will go to the file slurm-%j.out (where %j is the job ID)

#SBATCH --partition=instruction    # Use the instruction partition
#SBATCH --nodes=1   # Number of nodes to use
#SBATCH --ntasks-per-node=4   # Use 4 processor cores per node 
#SBATCH --time=0-0:10:0   # Walltime limit (DD-HH:MM:SS)
#SBATCH --mem=16G   # Maximum memory per node
#SBATCH --gres=gpu:0   # Required GPU hardware
#SBATCH --qos=instruction   # Quality of service
#SBATCH --job-name="Collab Filter Movie Rec"   # Job name to display in squeue
#SBATCH --mail-user=cjshep@iastate.edu   # Email address
#SBATCH --mail-type=BEGIN,END,FAIL

# LOAD MODULES, INSERT CODE, AND RUN YOUR PROGRAMS HERE

module load cuda
module load python

source /work/classtmp/cjshep/venv/MovieRec/bin/activate

python main.py