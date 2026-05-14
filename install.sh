# conda create -n at_vla python=3.10
# conda activate at_vla
pip install -U pip setuptools wheel
pip install -e .
cd ik_solver #for agibot go1 robot
pip install -e .
# Conda CUDA: headers/libs are under targets/x86_64-linux (g++ does not see them otherwise).
# if [ -n "${CONDA_PREFIX:-}" ] && [ -d "${CONDA_PREFIX}/targets/x86_64-linux/include" ]; then
#   export CPATH="${CONDA_PREFIX}/targets/x86_64-linux/include${CPATH:+:${CPATH}}"
#   export LIBRARY_PATH="${CONDA_PREFIX}/targets/x86_64-linux/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}"
# fi
pip install flash-attn --no-build-isolation #if you meet any problems with installation of flash-attn, you can check there original repository: https://github.com/Dao-AILab/flash-attention