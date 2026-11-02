# Reproduction guide

This page contains only the steps needed to reproduce the released PGL pipeline.

## Environment

```powershell
conda activate pytorch-clean
python -m pip install -e .
```

## Data links

- [PDBbind-CN](http://www.pdbbind.org.cn/download.php)
- [PDBbind+](https://www.pdbbind-plus.org.cn/download)
- [CASF-2016](https://www.pdbbind-plus.org.cn/casf)
- [LP-PDBBind repository](https://github.com/THGLab/LP-PDBBind)
- [LP-PDBBind.csv](https://raw.githubusercontent.com/THGLab/LP-PDBBind/master/dataset/LP_PDBBind.csv)
- [BDB2020+.tgz](https://raw.githubusercontent.com/THGLab/LP-PDBBind/master/dataset/BDB2020%2B.tgz)
- [BindingDB download](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp)
- [Uni-Mol](https://github.com/deepmodeling/Uni-Mol)
- [SaProt](https://github.com/westlake-repl/SaProt)

## Required files

```text
data/manifests/<split>.csv
data/labels/<split>.csv
data/context/<split>_unimol.npz   # 512 columns
data/context/<split>_saprot.npz   # 480 columns
```

The structure paths in each manifest point to the corresponding PDB and SDF files.
Use the identifier lists in `release/splits/` and the feature order in
`release/schema.json`.

## Commands

```powershell
pgl features --manifest data/manifests/<split>.csv --out work/<split>_tokens.npz

pgl context --tokens work/<split>_tokens.npz `
    --unimol data/context/<split>_unimol.npz `
    --saprot data/context/<split>_saprot.npz `
    --out work/<split>_features.npz
```

For CASF-2016 or BDB2020+, use the released readout:

```powershell
pgl predict --model weights/pgl/seed20261022 `
    --features work/<split>_features.npz `
    --out work/<split>_predictions.csv
```

For LP-PDBBind or PDBbind-2013, retrain on the corresponding released training
split and then run `pgl predict` on its test split.

The context blocks are generated outside this repository. PGL only aligns them by
`sample_id` and concatenates them with the 287-D contact block.
