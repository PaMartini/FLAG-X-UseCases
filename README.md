# FLAG-X UseCases

## Resources
- Flag-X Package: [GitHub](https://github.com/bionetslab/FLAG-X/tree/main), [Bioconda](https://anaconda.org/channels/bioconda/packages/flagx/overview)
- Documentation: [Read the Docs](https://flag-x.readthedocs.io/en/latest/)

## General
FLAG-X is used for the automatic classification of cell populations in flow cytometry data. The scripts provided here show examples to create an effective workflow using this tool in combination with a conventional flow cytometry software (the authors use Kaluza).

! The files used for training and inference must contain the same channels and must have been acquired under roughly the same measurement conditions!

## Recommended Workflow

### Data Verification and Preparation

**check_input** helps to verify which channels are present in the files and whether they match across all files. It also writes a concise metadata summary for `.h5ad` files.

**divide_h5ad** extracts configured categories from a single H5AD file. An optional `Mapping*.csv` beside the input adds an `obs['machine']` column matched by `sample_id`.

**export_from_h5ad** randomly selects up to `max_samples_category_machine` samples for each configured category and machine from the single H5AD file in `input_path`. 

**csv_format** Assigns the same channel names to all files. If necessary, deletes individual channels that are not present in all files.

**config_xxx.yml** These files should be used to define parameters for one training-inference task. Depending on the task, not all channels of the fcs files are used for training and inference.

**preprocess_fcs** adds a 1-based `event_nr` before downsampling, applies spillover compensation when a matrix is present. Channel deletion and optional harmonization use the same config settings as training. Each input produces a `_compensated.fcs` output. Set `export_uncompensated_fcs: true` to additionally export `_uncomp_w_spill.fcs` with the original values and spillover matrix, when available. 'event_nr' may be useful downstream to list events in populations of interest.

**csv_to_fcs** converts CSV files to FCS files without modifying event data. 

**fcs_preselection** is a modification of fcs_inference described below. A simple training and inference loop applying gating with only few markers can be used to enrich cells of interest by differential downsampling in large fcs files.

### Training

For the training, compile files=samples (usually 10 - 20) that contain all expected cell types ("populations") at least once in sufficient cell numbers. Not every sample needs to contain every cell type.

For the suggested workflow, two training runs are performed, one unsupervised run to concatenate files and perform dimensionality reduction to support gating, one unsupervised run to train the models for subsequent inference of new files.

**training_from_fcs** = unsupervised training: Script runs with fcs, lmd and csv. Applies downsampling if needed, concatenates the datasets, performs dimensionality reduction with SOM and TSNE, and performs automatic clustering using PARC. The raw data is exported as an FCS file along with the metadata (SOM map, TSNE map, PARC labels) thus calculated. CSV format is detected per file: English (comma-separated, decimal point) and German (semicolon-separated, decimal comma). Optionally pre-existing population mapping can be imported (see explantions in script)

After loading and compensation, for the purpose of harmonization, `training_from_fcs` removes channels named in `delete_channels` in config files (especially helpful for channels present in part of the fcs files, but not in others). Names not present in a file are ignored. When `harmonize_channels` is true, the remaining channels are renamed positionally using `all_channels`: every file must have the same number of remaining channels, in the same physical order, and `all_channels` must contain unique names (helpful, if channels have simlar, but not identical names in different files, e.g. 16-FITC in some files and CD16-FITC in other files). 

Gating: The exported FCS file containing concatenated data from several samples can then be gated using flow cytometry software (we use Kaluza for the ease of color coding), with the calculated metadata (SOM, TSNE, PARC) as additional channels facilitating the definition of the cell populations. Of course definition of cell populations in raw training files one by one instead of concatenated files is also possible.

Export data from cell populations of interest population-wise (one population per exported csv). Alternatively, if your software offers this option, export data with an additional column indicating the cell populations as 1, 2, 3...

**concatenate_csv** concatenates population-specific csv into one large csv with a column indicating the cell populations. Naming conventions are given in the script. Optionally, a heat map of marker expression in the different populations ist calculated.

**uncomp_pop_csv** can be used to map population assignments from `pop_assign*.csv` in `path_models` upon uncompensated FCS or LMD files in `path_unsup_training`. Useful if orginal population assignments are from compensated data and should now be applied to uncompensated data.

**training_labelled_csv** = supervised training, generates a SOM model and an MLP model on the compound csv containing the population annotations for inference. An FCS is also provided for control purposes.

### Inference

**fcs_inference** calculates the assignment of cells in new files by similarity to the training populations based on the models generated above. The population statistics (cell numbers and (optional) fluorescence intensities) are exported as a CSV table with one row for each file. The MLP model is routinely used for this purpose. An FCS file, which can be used to verify the population assignment channel via color labeling, is also exported.

Inference applies the same `delete_channels` and optional positional `harmonize_channels` settings as `training_from_fcs`, after optional compensation and before preprocessing.

Inference randomly downsamples each input file to a maximum `size_per_sample` events before batching, compensation and prediction. Population counts, medians, and exported FCS data describe the retained events, not the full input files. Files smaller than the limit are kept in full. Inference of larger numbers of files ist performed in batches. The file that takes a batch over `max_rows_per_batch` remains in that batch and the next file in the list is processed in a new batch. 

**fcs_simple_inference** loads the first `mlp_classifier*.pkl` in `path_models` and processes each FCS, LMD or English/German CSV in `path_inference` separately, without downsampling. Each `mapped_<input name>.fcs` contains all original channels (compensated when applicable) and an unscaled `population` channel.

### CytoNorm

**cytonorm_app** creates balanced batch references, trains and applies CytoNorm using a predefined `population` channel or FlowSOM clusters, exports normalized FCS files, and saves spline plots. Run it with `conda run -n flowsom-test python cytonorm_app.py`. Put input FCS files and one `metadata*.csv` in `data/apply_cytonorm/`; outputs are written under `results/apply_cytonorm/`. Set `SPLINE_METHOD = "fda"` in `cytonorm_app.py` to use landmark-based mappings
instead of the default CytoNorm quantile splines. 
