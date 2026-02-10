# Note about the usage of the filelist
Using the files in the filelist requires the following modifications in the config file:
- Subsample (200 files) from the `/eos/cms/store/group/phys_btag/ParticleEdge/Edge_dataset/MC/Wed_163118_New_Balance` BTV dataset
- **Use the `"isU"` and `"isD"` keys for the truth labels in the config (both in model init, and in .yml config). The `"isUD"` key is not available in the files anymore.**
