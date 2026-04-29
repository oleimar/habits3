#ifndef PHENOTYPE_HPP
#define PHENOTYPE_HPP

#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>


// The EvoLearn program runs evolutionary simulations
// Copyright (C) 2026  Olof Leimar
// See Readme.md in top repo directory for copyright notice

//************************* struct Phenotype ******************************

// Assumptions about GenType:
// types:
//   val_type
// member functions:
//   val_type Value()

template<typename GenType>
struct Phenotype {
// public:
    using flt = float;
    using vf_type = std::vector<flt>;
    using vi_type = std::vector<int>;
    using gen_type = GenType;
    using val_type = typename gen_type::val_type;
    Phenotype(int a_ncs = 2,
              const gen_type& gt = gen_type()) :
        ncs{a_ncs},
        w(ncs, 0),
        att(ncs, 1),
        hs(ncs, 0),
        n_feat(ncs, 0),
        l_feat(ncs, 0)
        { Assign(gt); }
    void Assign(const gen_type& gt);
    // Reset agent (in response to cue to turn on all attention)
    void Reset_agent();
    // Update of agent state
    void Update_agent();
    bool Female() const { return female; }
    // public data members
    flt w0;       // starting estimate of reward value
    flt alph_w;   // Rescorla-Wagner learning rate for w
    flt ah_prop;  // habit strength learning rate proportion of h_thr
    flt h_thr;    // threshold for turning off attention
    flt e_thr;    // threshold for new environment cue (reset above threshold)
    flt alph_h;   // habit strength learning rate
    flt Rew;      // perceived reward
    flt R_tot;    // lifetime reward (so far)
    flt delt;     // prediction error (TD error)
    int ncs;      // number of stimulus dimensions (= number of compound stims)
    int choice;   // choice
    int h_choice; // habitual choice
    int n_Rew;    // number of rewards so far since attention was off
    int n_off;    // number of stimulus dimensions with attention off
    int reset;    // flag for reset of agent
    int i_num;    // individual number in local group
    int g_num;    // local group number
    bool female;
    bool alive;
    vf_type w;         // estimates of reward values
    vf_type att;       // attention (1/0) to stimulus dimensions
    vf_type hs;        // consistency of choice (habit strength) estimate
    vi_type n_feat;    // number of times feature is observed on chosen CS
    vi_type l_feat;    // number of rounds lacking feature on chosen CS
};

template<typename GenType>
void Phenotype<GenType>::Assign(const gen_type& gt)
{
    val_type val = gt.Value();
    // assume val is a vector with components corresponding to the traits 
    // w0, alph_w, ah_prop, h_thr, e_thr
    w0 = val[0];
    alph_w = val[1];
    ah_prop = val[2];
    h_thr = val[3];
    e_thr = val[4];
    alph_h = ah_prop * h_thr;
    if (alph_h > 1) {
        alph_h = 0.9999; // cap habit learning rate to avoid numerical issues
    }
    Rew = 0;
    R_tot = 0;
    delt = 0;
    choice = 0;
    h_choice = 0;
    n_Rew = 0;
    n_off = 0;
    reset = 0;
    i_num = 0;
    g_num = 0;
    female = false;
    alive = false;
    for (int k = 0; k < ncs; ++k) {
        w[k] = w0;
        att[k] = 1;
        hs[k] = 0;
        n_feat[k] = 0;
        l_feat[k] = 0;
    }
}

template<typename GenType>
void Phenotype<GenType>::Reset_agent() {
    // turn on attention and reset for all dimensions
    for (int k = 0; k < ncs; ++k) {
        att[k] = 1;
        // reset estimated reward values
        w[k] = w0;
        // reset consistency of choice to zero
        hs[k] = 0;
        // reset count of feature observations
        n_feat[k] = 0;
        l_feat[k] = 0;
    }
    // attention is on for all dimensions
    n_off = 0;
    // reset count of rewards
    n_Rew = 0;
    // set reset flag
    reset = 1;
}

// Meta-learning update of agent state. If attention is on, the agent first
// updates the consistency of choice for the chosen option, then computes the 
// prediction error and updates the estimated value of the chosen feature. Next,
// the agent does bookkeeping, and decides whether to turn off attention. 

template<typename GenType>
void Phenotype<GenType>::Update_agent() {
    // update consistency of choice
    for (int k = 0; k < ncs; ++k) {
        if (att[k] > 0) { // update only if attention is on
            if (choice == k) {
                hs[k] += alph_h*(1 - hs[k]);
            } else {
                hs[k] += alph_h*(-hs[k]);
            }
        }
    }
    ++n_Rew;
    if (att[choice] > 0) {
        // compute prediction error
        delt = Rew - w[choice];
        // update estimated value of chosen feature
        w[choice] += alph_w*delt;
    } else {
        // attention is off for chosen feature; no update of w
        delt = 0;
    }
    // update book-keeping counts
    for (int k = 0; k < ncs; ++k) {
        if (att[k] > 0) {
            if (choice == k) {
                l_feat[k] = 0;
                ++n_feat[k];
            } else {
                // count rounds since feature was last chosen
                ++l_feat[k];
            }
        }
    }
    // check if attention to dimensions should be turned off
    for (int k = 0; k < ncs; ++k) {
        if (att[k] > 0) {
            if (choice == k) {
                 if (hs[k] > h_thr) {
                    // this is a "trigger" to turn off all attention
                    for (int j = 0; j < ncs; ++j) {
                        if (att[j] > 0) {
                            att[j] = 0;
                            n_feat[j] = 0;
                            l_feat[j] = 0;
                            ++n_off;
                        }
                    }
                    // set habitual choice to current choice
                    h_choice = choice;
                    break; // exit for loop over k
                }
            }
        }
    }
    // update total rewards (expected reproductive success)
    R_tot += Rew;
}

#endif // PHENOTYPE_HPP
