import awkward as ak
import numpy as np
from scripts.plot_utils import *
from scripts.config import *
from scripts.variables import *

import matplotlib.pyplot as plt
import mplhep as hep
import json 

def phi(x_arr, y_arr):
    phi_angle = np.arctan(y_arr/x_arr)

    phi_angle = np.where([a and b for a, b in zip(x_arr<0, y_arr>0)],  phi_angle + np.pi, phi_angle)
    phi_angle = np.where([a and b for a, b in zip(x_arr<0, y_arr<0)],  phi_angle - np.pi, phi_angle)
    
    return phi_angle
    
def delta_phi(arr1_phi , arr2_phi , mask = None):
    del_phi = arr1_phi - arr2_phi

    # Handling phi wraparound
    del_phi = ak.where(del_phi > np.pi, del_phi - 2*np.pi, del_phi)
    del_phi = ak.where(del_phi < -np.pi, del_phi + 2*np.pi, del_phi)

    if mask is not None:
        return del_phi[mask]
    else:
        return del_phi

def delta_r(arr1_eta , arr1_phi, arr2_eta, arr2_phi, mask = None):

    del_eta = arr1_eta - arr2_eta
    del_phi = delta_phi(arr1_phi , arr2_phi)
    
    del_r = np.sqrt(del_eta**2 + del_phi**2)
    if mask is not None:
        return del_r[mask]
    else:
        return del_r

def mass_invariant(pt1 , pt2 , eta1 , eta2 , phi1 , phi2 , mask = None):
    
    del_eta = eta1 - eta2
    del_phi = delta_phi(phi1 , phi2)
    m_inv = np.sqrt(2*pt1*pt2*(np.cosh(del_eta)-np.cos(del_phi)))
    if mask is not None:
        return m_inv[mask]
    else:
        return m_inv

def vectorize(pt, eta, phi, _4vector=False, mask=None):
    # Apply mask first to reduce computation
    if mask is not None:
        pt = pt[mask]
        eta = eta[mask]
        phi = phi[mask]
    
    # Compute trig functions once
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    sinh_eta = np.sinh(eta)
    
    px = pt * cos_phi
    py = pt * sin_phi
    pz = pt * sinh_eta
    
    if _4vector:
        E = pt * np.cosh(eta)
        return np.stack([E, px, py, pz], axis=0)
    else:
        return np.stack([px, py, pz], axis=0)


def collect_histograms(wrapper , mc_var_combined , mc_weights, lumi, shifting = False):
    processes , binning, width, center, hist_range , plot_range , name , signal_scaling = wrapper
    if shifting ==True: h = 0.15 ; ii = 0 ; d = 0.25
    else: h , ii , d = 0, 0, 0

    # Lists to collect all bkg/signal histograms
    bkg_hists = [] ; bkg_edges = [] ; bkg_labels = []
    signal_hists = [] ; signal_edges = [] ; signal_labels = []
    data_hists = [] ; data_edges = [] ; data_labels = []
    
    for i, proc in enumerate(processes):
        if config_dict[proc]["type"] == 'data':
            # data_hists, data_edges = compute_histogram(mc_var_combined[i], binning)   When all_DATA file   else ->
            mc_var_hist, mc_var_edges = compute_histogram(mc_var_combined[i], binning)
            data_hists.append(mc_var_hist)
            data_edges = mc_var_edges
            data_labels = [f"data: {proc}"]
        
        else:
            mc_var_hist, mc_var_edges = compute_histogram(mc_var_combined[i], binning, weights=mc_weights[i]) 
        
            # Normalize MC histogram
            if config_dict[proc]["type"] == 'bkg':
                mc_var_hist = (mc_var_hist * config_dict[proc]["Xsec"] * lumi)
            else: 
                mc_var_hist = (mc_var_hist * config_dict[proc]["Xsec"] * lumi * signal_scaling)
            
            # Collect histograms for stacking
            if config_dict[proc]["type"] == 'bkg':
                bkg_hists.append(mc_var_hist)
                bkg_edges.append(mc_var_edges)
                # Group similar processes or use shorter names
                proc_name = proc.replace('MC: ', '').replace('_PT-', ' PT').replace('to', '-')
                bkg_labels.append(proc_name)
            else:
                signal_hists.append(mc_var_hist)
                signal_edges.append(mc_var_edges+ii*h-d)
                signal_labels.append(f"Signal: {proc}")
                ii = ii+1

    return bkg_hists, bkg_edges, bkg_labels, signal_hists, signal_edges, signal_labels, data_hists, data_edges, data_labels

def weight_handle_scaling_pred(weights_series):
    # Handle negative weights by replacing them with 1 and rescaling
    sig_sum = weights_series.sum()
    weights_adjusted = np.where(weights_series >= 0, weights_series, 1.0)
    sig_sum_abs = weights_adjusted.sum()
    weights_scaled = weights_adjusted * (sig_sum / sig_sum_abs)
    return weights_scaled
    
# def funk_sender(var_name , proc, mask= True):
#     if var_name == 'm_gg':
#         return m_gg[proc]
        
#     elif var_name == 'leadPt_by_mass':
#         return photon_pt[proc][:,0]/m_gg[proc]
        
#     elif var_name == 'subleadPt_by_mass':
#         return photon_pt[proc][:,1]/m_gg[proc]
        
#     elif var_name == 'photon_cos_del_phi':
#         return photon_cos_del_phi[proc]
        
#     elif var_name == 'eta_g1':
#         return photon_eta[proc][:, 0]
        
#     elif var_name == 'eta_g2':
#         return photon_eta[proc][:, 1]

# # Lepton variables (at least 1 lepton)
#     elif var_name == 'pt_l1':
#         return lep_pt[proc][:,0]

#     elif var_name == 'eta_l1':
#         return lep_eta[proc][:,0]

#     elif var_name == 'delta_r_lead_lead_lep':
#         return delta_r_lead_lead_lep[proc]

#     elif var_name == 'delta_r_sublead_lead_lep':
#         return delta_r_sublead_lead_lep[proc]

# # Lepton variables (at least 2 leptons)      
#     elif var_name == 'pt_l2':
#         return lep_pt[proc][:,1]

#     elif var_name == 'eta_l2':
#         return lep_eta[proc][:,1]

#     elif var_name == 'delta_r_lead_sublead_lep':
#         return delta_r_lead_sublead_lep[proc]

#     elif var_name == 'delta_r_sublead_sublead_lep':
#         return delta_r_sublead_sublead_lep[proc]
        
#     elif var_name == 'M_ll':
#         return m_ll[proc]

#     elif var_name == 'lepton_cos_del_phi':
#         return lepton_cos_del_phi[proc]

#     elif var_name == 'theta_photons_leptons':
#         return theta_photons_leptons[proc]

# # Jet variables
#     elif var_name == 'jet1_pt':
#         return jet_pt[proc][:,0]

#     elif var_name == 'jet2_pt':
#         return jet_pt[proc][:,1]

#     elif var_name == 'jet1_btagDeepFlavB':
#         return jet_btagDeepFlavB[proc][:,0]

#     elif var_name == 'jet2_btagDeepFlavB':
#         return jet_btagDeepFlavB[proc][:,1]

#     elif var_name == 'Njet':
#         return Njet[proc]

# # MET variables
#     elif var_name == 'MET':
#         return MET_sumEt[proc]

#     elif var_name == 'MT_lep_MET':
#         return MT_lep_MET[proc]