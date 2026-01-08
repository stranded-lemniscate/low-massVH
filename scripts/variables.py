import numpy as np
import awkward as ak

plot_variables = {
    # Photon variables
    'm_gg': {
        'array': 'm_gg[proc]',
        'name': 'mass',
        'xlabel': r'$m(\gamma \gamma)$',
        'plot_range': [65, 120],
        'hist_range': [64.999999, 120],
        'bins': 55
    },
    
    'leadPt_by_mass': {
        'array': 'photon_pt[proc][:,0]/m_gg[proc]',
        'name': 'leadPt_by_mass',
        'xlabel': r'$P_T(\gamma_1)/m(\gamma \gamma)$',
        'plot_range': [0, 7],
        'hist_range': [0, 7],
        'bins': 15
    },
    
    'subleadPt_by_mass': {
        'array': 'photon_pt[proc][:,1]/m_gg[proc]',
        'name': 'subleadPt_by_mass',
        'xlabel': r'$P_T(\gamma_2)/m(\gamma \gamma)$',
        'plot_range': [-0, 4],
        'hist_range': [-0, 4],
        'bins': 10
    },
    
    'photon_cos_del_phi': {
        'array': 'photon_cos_del_phi[proc]',
        'name': 'photon_cos_del_phi',
        'xlabel': r'$cos (\Delta \phi (\gamma \gamma))$',
        'plot_range': [-1, 1],
        'hist_range': [-1.000001, 1],
        'bins': 15
    },
    
    'eta_g1': {
        'array': 'photon_eta[proc][:, 0]',
        'name': 'eta_g1',
        'xlabel': r'$ \eta(\gamma_1) $',
        'plot_range': [-2.5, 2.5],
        'hist_range': [-2.500005, 2.5],
        'bins': 15
    },
    
    'eta_g2': {
        'array': 'photon_eta[proc][:, 1]',
        'name': 'eta_g2',
        'xlabel': r'$ \eta(\gamma_2) $',
        'plot_range': [-2.5, 2.5],
        'hist_range': [-2.500005, 2.5],
        'bins': 15
    },
    
    'photonID_g1': {
        'array': 'photonID[proc][:, 0]',
        'name': 'photonID_g1',
        'xlabel': r'$ MVA\ ID(\gamma_1) $',
        'plot_range': [-1, 1],
        'hist_range': [-1.000001, 1],
        'bins': 21
    },
    
    'photonID_g2': {
        'array': 'photonID[proc][:, 1]',
        'name': 'photonID_g2',
        'xlabel': r'$ MVA\ ID(\gamma_2) $',
        'plot_range': [-1, 1],
        'hist_range': [-1.000001, 1],
        'bins': 21
    },
    
    # Lepton variables (at least 1 lepton)
    'pt_l1': {
        'array': 'lep_pt[proc][:,0]',
        'name': 'pt_l1',
        'xlabel': r'$ P_T(l_1) $',
        'plot_range': [0, 225],
        'hist_range': [-0.000001, 250.00001],
        'bins': 25
    },
    
    'pt_l2': {
        'array': 'lep_pt[proc][:,1]',
        'name': 'pt_l2',
        'xlabel': r'$ P_T(l_2) $',
        'plot_range': [0, 225],
        'hist_range': [-0.000001, 250.00001],
        'bins': 25
    },
    
    'eta_l1': {
        'array': 'lep_eta[proc][:,0]',
        'name': 'eta_l1',
        'xlabel': r'$ \eta(l_1) $',
        'plot_range': [-2.5, 2.5],
        'hist_range': [-2.500001, 2.5],
        'bins': 21
    },
    
    'eta_l2': {
        'array': 'lep_eta[proc][:,1]',
        'name': 'eta_l2',
        'xlabel': r'$ \eta(l_2) $',
        'plot_range': [-2.5, 2.5],
        'hist_range': [-2.500001, 2.5],
        'bins': 21
    },
    
    'delta_r_lead_lead_lep': {
        'array': 'delta_r_lead_lead_lep[proc]',
        'name': 'delta_r_lead_lead_lep',
        'xlabel': r'$ \Delta R (\gamma_1 l_1) $',
        'plot_range': [0, 6.5],
        'hist_range': [0, 6.5],
        'bins': 15
    },
    
    'delta_r_sublead_lead_lep': {
        'array': 'delta_r_sublead_lead_lep[proc]',
        'name': 'delta_r_sublead_lead_lep',
        'xlabel': r'$ \Delta R (\gamma_2 l_1) $',
        'plot_range': [0, 6.5],
        'hist_range': [0, 6.5],
        'bins': 15
    },
    
    # Lepton variables (at least 2 leptons)
    'delta_r_lead_sublead_lep': {
        'array': 'delta_r_lead_sublead_lep[proc]',
        'name': 'delta_r_lead_sublead_lep',
        'xlabel': r'$ \Delta R (\gamma_1 l_2) $',
        'plot_range': [0, 6.5],
        'hist_range': [0, 6.5],
        'bins': 15
    },
    
    'delta_r_sublead_sublead_lep': {
        'array': 'delta_r_sublead_sublead_lep[proc]',
        'name': 'delta_r_sublead_sublead_lep',
        'xlabel': r'$ \Delta R (\gamma_2 l_2) $',
        'plot_range': [0, 6.5],
        'hist_range': [0, 6.5],
        'bins': 15
    },
    
    'M_ll': {
        'array': 'm_ll[proc]',
        'name': 'M_ll',
        'xlabel': r'$ M_{ll} $',
        'plot_range': [50, 130],
        'hist_range': [49.99999, 130],
        'bins': 8
    },
    
    'lepton_cos_del_phi': {
        'array': 'lepton_cos_del_phi[proc]',
        'name': 'lepton_cos_del_phi',
        'xlabel': r'$cos (\Delta \phi (ll))$',
        'plot_range': [-1, 1],
        'hist_range': [-1.000001, 1],
        'bins': 15
    },
    
    'theta_photons_leptons': {
        'array': 'theta_photons_leptons[proc]',
        'name': 'theta_photons_leptons',
        'xlabel': r'$\theta(\gamma \gamma , l l)$',  
        'plot_range': [-0, 3.15],
        'hist_range': [-0.000001, 3.15],
        'bins': 5
    },
    
    # Jet variables (at least 1 jet)
    'Njet': {
        'array': 'Njet[proc]',
        'name': 'Njet',
        'xlabel': r'$ Njet $',
        'plot_range': [0, 15.6],
        'hist_range': [-0.1, 15.4],
        'bins': 31
    },
    
    'jet1_pt': {
        'array': 'jet_pt[proc][:,0]',
        'name': 'jet1_pt',
        'xlabel': r'$ P_T (jet_1) $',
        'plot_range': [0, 600],
        'hist_range': [0, 600],
        'bins': 30
    },
    
    'jet2_pt': {
        'array': 'jet_pt[proc][:,1]',
        'name': 'jet2_pt',
        'xlabel': r'$ P_T (jet_2) $',
        'plot_range': [0, 600],
        'hist_range': [0, 600],
        'bins': 30
    },
    
    'jet1_btagDeepFlavB': {
        'array': 'jet_btagDeepFlavB[proc][:,0]',
        'name': 'jet1_btagDeepFlavB',
        'xlabel': r'$ btagDeepFlavB (jet_1) $',
        'plot_range': [-0, 1],
        'hist_range': [-0.000001, 1],
        'bins': 15
    },
    
    'jet2_btagDeepFlavB': {
        'array': 'jet_btagDeepFlavB[proc][:,1]',
        'name': 'jet2_btagDeepFlavB',
        'xlabel': r'$ btagDeepFlavB (jet_2) $',
        'plot_range': [-0, 1],
        'hist_range': [-0.000001, 1],
        'bins': 15
    },

    # MET variable
    
    'MT_lep_MET': {
            'array': 'MT_lep_MET[proc]',
            'name': 'MT_lep_MET',
            'xlabel': r'$ MT(lep,MET) $',
            'plot_range': [-5, 200],
            'hist_range': [-5, 200],
            'bins': 20
        },
    'MET': {
        'array': 'MET_pt[proc]',
        'name': 'MET',
        'xlabel': r'$ MET $',
        'plot_range': [0, 500],
        'hist_range': [-0.000001, 500],
        'bins': 20
    },
    'photons_met_delta_phi': {
        'array': 'photons_met_delta_phi[proc]',
        'name': 'photons_met_delta_phi',
        'xlabel': r'$\phi(\gamma \gamma,MET)$',
        'plot_range': [-4, 4],
        'hist_range': [-4, 4],
        'bins': 20
    },
    'BDT': {
        'array': 'bdt_scores[proc]',
        'name': 'BDT_score',
        'xlabel': r' BDT Score (S:1 ; B:0) ',
        'plot_range': [0, 1],
        'hist_range': [0, 1],
        'bins': 25
    }
}

err_low = ak.Array([
    0,    0.827246,    1.29181,    1.6327,    1.91434,    2.15969,    2.37993,    2.58147,    2.76839,    2.94346,
    3.10869,    3.26558,    3.41527,    3.55866,    3.6965,    3.82938,    3.9578,    4.08218,    4.20289,    4.32022,
    4.43445,    4.54581,    4.6545,    4.76072,    4.86461,    4.96633,    5.06601,    5.16377,    5.25971,    5.35393,
    5.44652,    5.53757,    5.62714,    5.7153,    5.80213,    5.88767,    5.972,    6.05514,    6.13716,    6.2181,
    6.298,    6.3769,    6.45483,    6.53183,    6.60794,    6.68318,    6.75758,    6.83117,    6.90398,    6.97603,
    7.04734,    7.11793,    7.18784,    7.25707,    7.32564,    7.39358,    7.4609,    7.52762,    7.59375,    7.65931,
    7.72432,    7.78878,    7.85271,    7.91613,    7.97904,    8.04146,    8.1034,    8.16487,    8.22588,    8.28644,
    8.34657,    8.40626,    8.46553,    8.52439,    8.58284,    8.6409,    8.69858,    8.75587,    8.81279,    8.86934,
    8.92554,    8.98138,    9.03688,    9.09204,    9.14687,    9.20137,    9.25555,    9.30942,    9.36298,    9.41623,
    9.46918,    9.52183,    9.5742,    9.62628,    9.67809,    9.72961,    9.78087,    9.83185,    9.88258,    9.93304,
    9.98325])

err_up = ak.Array([
    1.84102,    2.29953,    2.63786,    2.91819,    3.16275,    3.38247,    3.58364,    3.77028,    3.94514,    4.1102,
    4.26695,    4.41652,    4.55982,    4.69757,    4.83038,    4.95874,    5.08307,    5.20372,    5.32101,    5.4352,
    5.54652,    5.65518,    5.76137,    5.86523,    5.96693,    6.06659,    6.16432,    6.26024,    6.35445,    6.44702,
    6.53805,    6.6276,    6.71575,    6.80257,    6.8881,    6.97241,    7.05555,    7.13756,    7.21848,    7.29837,
    7.37726,    7.45519,    7.53218,    7.60828,    7.68351,    7.7579,    7.83149,    7.90429,    7.97633,    8.04763,
    8.11822,    8.18812,    8.25735,    8.32592,    8.39385,    8.46117,    8.52788,    8.59401,    8.65956,    8.72456,
    8.78902,    8.85295,    8.91637,    8.97927,    9.04169,    9.10363,    9.16509,    9.2261,    9.28666,    9.34678,
    9.40647,    9.46574,    9.52459,    9.58304,    9.6411,    9.69877,    9.75606,    9.81298,    9.86953,    9.92572,
    9.98157,    10.0371,    10.0922,    10.147,    10.2015,    10.2557,    10.3096,    10.3631,    10.4164,    10.4693,
    10.522,    10.5744,    10.6264,    10.6782,    10.7298,    10.781,    10.832,    10.8827,    10.9332,    10.9834,
    11.0334])