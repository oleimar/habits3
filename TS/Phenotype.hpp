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
        y_bar(ncs, 0),
        rho_hat(ncs, 0),
        tau_hat(ncs, 1),
        att(ncs, 1),
        hs(ncs, 0),
        n_chs(ncs, 0)
        { Assign(gt); }
    void Assign(const gen_type& gt,
        flt a_rho0 = 0, flt a_tau0 = 1, flt a_tauR = 16);
    // Make choice using Thompson sampling (srn should be vector of ncs
    //  standard normal random numbers)
    void Make_choice(const vf_type& srn);
    // Reset agent (in response to cue to turn on all attention)
    void Reset_agent();
    // Update of agent state
    void Update_agent();
    bool Female() const { return female; }
    // public data members
    flt alph_h;   // habit strength learning rate
    flt h_thr;    // threshold for turning off attention
    flt e_thr;    // threshold for new environment cue (reset above threshold)
    flt rho0;     // mean of log-scale prior feature values
    flt tau0;     // precision of log-scale prior feature values
    flt tauR;     // precision of log-scale reward variation
    flt Rew;      // perceived reward
    flt R_tot;    // lifetime reward (so far)
    int ncs;      // number of stimulus dimensions (= number of compound stims)
    int choice;   // choice
    int h_choice; // habitual choice
    int n_Rew;    // number of rewards so far since attention was off
    int n_off;    // number of stimulus dimensions with attention off
    int reset;    // flag for environment change (reset)
    int i_num;    // individual number in local group
    int g_num;    // local group number
    bool female;
    bool alive;
    vf_type y_bar;     // mean log-scale rewards
    vf_type rho_hat;   // log-scale mean parameters
    vf_type tau_hat;   // log-scale precision parameters
    vf_type att;       // attention (1/0) to stimulus dimensions
    vf_type hs;        // consistency of choice (habit strength) estimate
    vi_type n_chs;     // number of times feature is observed on chosen CS
};

template<typename GenType>
void Phenotype<GenType>::Assign(const gen_type& gt,
    flt a_rho0, flt a_tau0, flt a_tauR)
{
    val_type val = gt.Value();
    // assume val is a vector with components corresponding to the traits 
    // alph_h, h_thr, e_thr
    alph_h = val[0];
    h_thr = val[1];
    e_thr = val[2];
    rho0 = a_rho0;
    tau0 = a_tau0;
    tauR = a_tauR;
    Rew = 0;
    R_tot = 0;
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
        y_bar[k] = 0;
        rho_hat[k] = rho0;
        tau_hat[k] = tau0;
        att[k] = 1;
        hs[k] = 0;
        n_chs[k] = 0;
    }
}

// Choose option using the TS procedure
template<typename GenType>
void Phenotype<GenType>::Make_choice(const vf_type& srn) {
    // vector of random draws from log-scale posteriors
    flt lo_val = -4/std::sqrt(tau0);
    vf_type y_hat(ncs, lo_val);
    for (int k = 0; k < ncs; ++k) {
        if (att[k] > 0) {
            y_hat[k] = rho_hat[k] + srn[k]/std::sqrt(tau_hat[k]);
        }
    }
    if (n_off < ncs) {
        choice = std::distance(y_hat.begin(), 
            std::max_element(y_hat.begin(), y_hat.end()));
    }
    // if all attention is off, then keep the previous choice
}

template<typename GenType>
void Phenotype<GenType>::Reset_agent() {
    // turn on attention and reset for all dimensions
    for (int k = 0; k < ncs; ++k) {
        y_bar[k] = 0;
        rho_hat[k] = rho0;
        tau_hat[k] = tau0;
        att[k] = 1;
        // reset consistency of choice to zero
        hs[k] = 0;
        // reset count of choices
        n_chs[k] = 0;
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

    // update posterior parameters (if attention is on for chosen feature)
    if (att[choice] > 0) {
        // update mean log-scale reward
        y_bar[choice] += (std::log(Rew) - y_bar[choice])/(n_chs[choice] + 1);
        // update number of times this feature has been chosen
        ++n_chs[choice];
        // update log-scale mean parameter
        rho_hat[choice] = (rho_hat[choice]*tau_hat[choice] + 
            tauR*y_bar[choice])/(tau_hat[choice] + tauR);
        // update log-scale precision parameter
        tau_hat[choice] += tauR;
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
