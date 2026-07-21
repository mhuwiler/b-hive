import awkward as ak
import numpy as np
from functools import reduce
from utils.coffea_processors.base import DataPreprocessing_BaseClass
from utils.dataset.structured_arrays import (
    structured_array_from_tree,
    structured_array_from_tree_truth_from_dict,
    structured_custom_array_from_tree,
)

class PFCandidateAndVertexProcessing(DataPreprocessing_BaseClass):
    
    def callColumnAccumulator(self, output, events, flag, **kwargs):
        
        pt_key = getattr(self, "pt_key", "BToKMuMu_pt")
        eta_key = getattr(self, "eta_key", "BToKMuMu_eta")


        
        passing_pt = (events[pt_key] >= min(self.bins_pt)) & (events[pt_key] < max(self.bins_pt))
        passing_eta = (events[eta_key] >= min(self.bins_eta)) & (events[eta_key] < max(self.bins_eta))
        
        event_kinematic_mask = ak.any(passing_pt & passing_eta, axis=1)
        kinematic_slice_np = ak.to_numpy(event_kinematic_mask)

        
        if isinstance(self.truths, dict):
            truth_arr = structured_array_from_tree_truth_from_dict(
                events=events,
                truth_dict=self.truths,
                precision=bool,
                feature_length=1,
            )
            truth_mask_eval = reduce(np.logical_or, [truth_arr[truth] for truth in self.truths.keys()])
        else:
            event_level_truths = {}
            for truth_key in self.truths:
                branch_data = events[truth_key]
                event_level_truths[truth_key] = ak.to_numpy(ak.any(branch_data != 0, axis=1)) if branch_data.ndim > 1 else ak.to_numpy(branch_data).astype(bool)
            
            truth_mask_eval = reduce(np.logical_or, [event_level_truths[truth] for truth in self.truths])
            dtype_spec = [(truth, bool) for truth in self.truths]
            truth_arr = np.zeros(len(events), dtype=dtype_spec)
            for truth in self.truths:
                truth_arr[truth] = event_level_truths[truth]

        data_slice = (kinematic_slice_np & truth_mask_eval).astype(bool)
        truth_arr = truth_arr[data_slice]
        events_sliced = events[data_slice]

        
        core_global_keys = [k for k in self.global_features if k not in [pt_key, eta_key]]
        global_arr = structured_custom_array_from_tree(
            events=events_sliced,
            keys=core_global_keys,
            custom_keys=[key for d in self.global_custom_features for key, val in d.items()],
            custom_formulas=[val for d in self.global_custom_features for key, val in d.items()],
            precision=self.precision,
            feature_length=1,
        )

        
        rep_pt = np.clip(np.nan_to_num(ak.to_numpy(ak.max(events_sliced[pt_key], axis=1)), nan=0.0), min(self.bins_pt), max(self.bins_pt) - 1e-4)
        rep_eta = np.clip(np.nan_to_num(ak.to_numpy(ak.max(abs(events_sliced[eta_key]), axis=1)), nan=0.0), min(self.bins_eta), max(self.bins_eta) - 1e-4)

        
        new_dtype = global_arr.dtype.descr + [(pt_key, global_arr.dtype[0]), (eta_key, global_arr.dtype[0])]
        updated_global_arr = np.empty(global_arr.shape, dtype=new_dtype)
        for name in global_arr.dtype.names:
            updated_global_arr[name] = global_arr[name]
        updated_global_arr[pt_key] = rep_pt
        updated_global_arr[eta_key] = rep_eta
        global_arr = updated_global_arr

        
        cpf_arr = structured_custom_array_from_tree(events=events_sliced, keys=self.cpf, custom_keys=[key for d in self.cpf_custom for key, val in d.items()], custom_formulas=[val for d in self.cpf_custom for key, val in d.items()], precision=self.precision, feature_length=self.n_cpf)
        npf_arr = structured_custom_array_from_tree(events=events_sliced, keys=self.npf, custom_keys=[key for d in self.npf_custom for key, val in d.items()], custom_formulas=[val for d in self.npf_custom for key, val in d.items()], precision=self.precision, feature_length=self.n_npf)
        vtx_arr = structured_custom_array_from_tree(events=events_sliced, keys=self.vtx, custom_keys=[key for d in self.vtx_custom for key, val in d.items()], custom_formulas=[val for d in self.vtx_custom for key, val in d.items()], precision=self.precision, feature_length=self.n_vtx)
        lt_arr = structured_custom_array_from_tree(events=events_sliced, keys=self.lt, custom_keys=[key for d in self.lt_custom for key, val in d.items()], custom_formulas=[val for d in self.lt_custom for key, val in d.items()], precision=self.precision, feature_length=self.n_lt)

        
        nan_mask = reduce(np.logical_and, [~np.any(np.isnan(arr[k]), axis=1) if arr.dtype.names else np.ones(len(global_arr), dtype=bool) for arr in [cpf_arr, npf_arr, vtx_arr, lt_arr] for k in arr.dtype.names] + [~np.any(np.isnan(global_arr[k])) for k in global_arr.dtype.names])

        return global_arr[nan_mask], cpf_arr[nan_mask], npf_arr[nan_mask], vtx_arr[nan_mask], lt_arr[nan_mask], truth_arr[nan_mask], (np.ones(len(global_arr)) * flag)[nan_mask]

    def saveOutput(self, output_location, global_arr, cpf_arr, npf_arr, vtx_arr, lt_arr, truth, process):
        np.savez(output_location, global_features=global_arr, cpf_arr=cpf_arr, npf_arr=npf_arr, vtx_arr=vtx_arr, lt_arr=lt_arr, truth=truth, process=process)