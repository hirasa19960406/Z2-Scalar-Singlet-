#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <unistd.h>
#include <sys/wait.h>

#include "models/Z2_scalar_singlet_model.hpp"
#include "phase_finder.hpp"
#include "transition_finder.hpp"
#include "action_calculator.hpp"
#include "logger.hpp"

const std::string output_file_name = "Z2ScalarSingletModel_Inverse_Results.txt";

// ================================================================
// Helper: Linearly interpolate VEV X(T) along a traced Phase
// ================================================================
Eigen::VectorXd interpolate_vev(const PhaseTracer::Phase& phase, double T)
{
    const auto& Ts = phase.T;
    const auto& Xs = phase.X;

    if (T <= Ts.front()) return Xs.front();
    if (T >= Ts.back())  return Xs.back();

    auto it = std::lower_bound(Ts.begin(), Ts.end(), T);
    std::size_t idx = std::distance(Ts.begin(), it);
    if (idx == 0) return Xs[0];

    double T0 = Ts[idx - 1];
    double T1 = Ts[idx];
    double frac = (T - T0) / (T1 - T0);
    return Xs[idx - 1] + frac * (Xs[idx] - Xs[idx - 1]);
}

// ================================================================
// Helper: Find inverse nucleation temperature TN > TC via Path Deformation
// ================================================================
bool find_inverse_Tn(
    const PhaseTracer::Transition& tr,
    const EffectivePotential::Z2ScalarSingletModel& model,
    PhaseTracer::ActionCalculator& ac,
    double& TN_out,
    Eigen::VectorXd& true_vac_TN_out,
    Eigen::VectorXd& false_vac_TN_out,
    double target_S3_over_T = 140.0,
    double tol = 1e-2)
{
    if (!std::isfinite(tr.TC) || tr.TC <= 0.0)
        return false;

    double T_max = std::min(tr.true_phase.T.back(), tr.false_phase.T.back());
    if (T_max <= tr.TC + 1e-3)
        return false;

    double T_check = tr.TC + 0.05 * (T_max - tr.TC);
    Eigen::VectorXd v1_chk = interpolate_vev(tr.true_phase, T_check);
    Eigen::VectorXd v2_chk = interpolate_vev(tr.false_phase, T_check);

    const PhaseTracer::Phase* phys_true_phase  = nullptr;
    const PhaseTracer::Phase* phys_false_phase = nullptr;

    if (model.V(v1_chk, T_check) < model.V(v2_chk, T_check)) {
        phys_true_phase  = &tr.true_phase;
        phys_false_phase = &tr.false_phase;
    } else {
        phys_true_phase  = &tr.false_phase;
        phys_false_phase = &tr.true_phase;
    }

    auto f = [&](double T) -> double {
        Eigen::VectorXd v_true  = interpolate_vev(*phys_true_phase, T);
        Eigen::VectorXd v_false = interpolate_vev(*phys_false_phase, T);

        if (model.V(v_true, T) >= model.V(v_false, T))
            return 1e9;

        double S3 = ac.get_action(v_true, v_false, T);
        if (!std::isfinite(S3) || S3 <= 0.0)
            return 1e9;

        return (S3 / T) - target_S3_over_T;
    };

    double T_low  = tr.TC + 0.01 * (T_max - tr.TC);
    double T_high = T_max - 1e-3;
    int n_steps   = 50;
    double dT     = (T_high - T_low) / n_steps;

    double bracket_low  = T_low;
    double bracket_high = -1.0;

    for (int i = 1; i <= n_steps; ++i) {
        double T_test = T_low + i * dT;
        if (f(T_test) < 0.0) {
            bracket_high = T_test;
            break;
        }
        bracket_low = T_test;
    }

    if (bracket_high < 0.0)
        return false;

    while ((bracket_high - bracket_low) > tol) {
        double T_mid = 0.5 * (bracket_low + bracket_high);
        if (f(T_mid) > 0.0)
            bracket_low = T_mid;
        else
            bracket_high = T_mid;
    }

    TN_out           = 0.5 * (bracket_low + bracket_high);
    true_vac_TN_out  = interpolate_vev(*phys_true_phase, TN_out);
    false_vac_TN_out = interpolate_vev(*phys_false_phase, TN_out);
    return true;
}

// ================================================================
// Run one parameter point
// ================================================================
void run_point(double lambda_hs, double m_s)
{
    EffectivePotential::Z2ScalarSingletModel model;
    model.set_m_s(m_s);
    model.set_lambda_hs(lambda_hs);

    if (!model.check())
        return;

    PhaseTracer::PhaseFinder pf(model);
    pf.set_seed(0);

    try {
        pf.find_phases();
    } catch (...) {
        return;
    }

    PhaseTracer::ActionCalculator ac(model);
    ac.set_action_calculator(PhaseTracer::ActionMethod::PathDeformation);

    PhaseTracer::TransitionFinder tf(pf, ac);

    try {
        tf.find_transitions();
    } catch (...) {
        return;
    }

    auto transitions = tf.get_transitions();

    std::ofstream file(output_file_name, std::ios::app);
    if (!file.is_open()) {
        std::cerr << "Could not open output file\n";
        return;
    }

    if (transitions.empty()) {
        file << lambda_hs << "\t" << m_s << "\t" << 0 << "\n";
        file.close();
        return;
    }

    struct ValidInverseResult {
        double TC;
        double TN;
        Eigen::VectorXd true_vac_TN;
        Eigen::VectorXd false_vac_TN;
    };

    std::vector<ValidInverseResult> valid_results;

    for (const auto& tr : transitions)
    {
        if (!std::isfinite(tr.TC) || tr.TC <= 0.0)
            continue;

        if (tr.true_vacuum.size() != 2 || tr.false_vacuum.size() != 2)
            continue;

        if (tr.message == PhaseTracer::SUCCESS &&
            std::isfinite(tr.TN) &&
            tr.TN > tr.TC &&
            tr.true_vacuum_TN.size() == 2 &&
            tr.false_vacuum_TN.size() == 2)
        {
            valid_results.push_back({tr.TC, tr.TN, tr.true_vacuum_TN, tr.false_vacuum_TN});
        }
        else
        {
            double TN_inv = -1.0;
            Eigen::VectorXd v_true_TN, v_false_TN;

            if (find_inverse_Tn(tr, model, ac, TN_inv, v_true_TN, v_false_TN)) {
                valid_results.push_back({tr.TC, TN_inv, v_true_TN, v_false_TN});
            }
        }
    }

    if (valid_results.empty()) {
        file << lambda_hs << "\t" << m_s << "\t" << 0 << "\n";
        file.close();
        return;
    }

    for (const auto& res : valid_results)
    {
        double V1 = model.V(res.true_vac_TN, res.TN);
        double V2 = model.V(res.false_vac_TN, res.TN);
        double dV = V1 - V2;

        const double V_ABS_TOL = 1.0e-6;
        const double V_REL_TOL = 1.0e-8;
        double Vscale = std::max(std::abs(V1), std::abs(V2));
        double Vtol   = std::max(V_ABS_TOL, V_REL_TOL * Vscale);

        double h_true_phys, s_true_phys;
        double h_false_phys, s_false_phys;
        std::string vacuum_check;

        if (dV < -Vtol) {
            h_true_phys  = res.true_vac_TN[0];
            s_true_phys  = res.true_vac_TN[1];
            h_false_phys = res.false_vac_TN[0];
            s_false_phys = res.false_vac_TN[1];
            vacuum_check = "OK";
        } else if (dV > Vtol) {
            h_true_phys  = res.false_vac_TN[0];
            s_true_phys  = res.false_vac_TN[1];
            h_false_phys = res.true_vac_TN[0];
            s_false_phys = res.true_vac_TN[1];
            vacuum_check = "LABEL_REVERSED";
        } else {
            h_true_phys  = NAN;
            s_true_phys  = NAN;
            h_false_phys = NAN;
            s_false_phys = NAN;
            vacuum_check = "DEGENERATE";
        }

        bool valid_nucleation = (res.TN > res.TC);

        // ========================================================
        // Calculate alpha_n = (theta_+ - theta_-) / (3 w_+) at TN
        // using model.get_pressure(), get_energy(), get_enthalpy()
        // ========================================================
        double alpha_n = NAN;

        if (valid_nucleation && vacuum_check != "DEGENERATE") {
            Eigen::VectorXd phi_plus(2), phi_minus(2);
            phi_plus  << h_false_phys, s_false_phys;
            phi_minus << h_true_phys,  s_true_phys;

            double p_plus  = model.get_pressure(phi_plus, res.TN);
            double e_plus  = model.get_energy(phi_plus, res.TN);
            double w_plus  = model.get_enthalpy(phi_plus, res.TN);

            double p_minus = model.get_pressure(phi_minus, res.TN);
            double e_minus = model.get_energy(phi_minus, res.TN);

            double theta_plus  = e_plus  - 3.0 * p_plus;
            double theta_minus = e_minus - 3.0 * p_minus;

            if (std::abs(w_plus) > 1e-1) {
                alpha_n = (theta_plus - theta_minus) / (3.0 * w_plus);
            }
        }

        const double H_ZERO   = 1.0;   // GeV
        const double H_BROKEN = 10.0;  // GeV
        const double S_ZERO   = 1.0;   // GeV
        const double S_BROKEN = 10.0;  // GeV

        std::string transition_type;

        if (!valid_nucleation) {
            transition_type = "NO_VALID_INVERSE_NUCLEATION";
        } else if (vacuum_check == "DEGENERATE") {
            transition_type = "DEGENERATE";
        } else if (std::abs(h_false_phys) > H_BROKEN &&
                   std::abs(h_true_phys)  < H_ZERO) {
            transition_type = "EW_INVERSE_RESTORATION";
        } else if (std::abs(s_false_phys) > S_BROKEN &&
                   std::abs(s_true_phys)  < S_ZERO) {
            transition_type = "SINGLET_INVERSE_RESTORATION";
        } else {
            transition_type = "OTHER_INVERSE";
        }

        file << lambda_hs << "\t"
             << m_s << "\t"
             << valid_results.size() << "\t"
             << res.TC << "\t"
             << res.TN << "\t"
             << alpha_n << "\t"
             << h_false_phys << "\t" << s_false_phys << "\t"
             << h_true_phys  << "\t" << s_true_phys  << "\t"
             << vacuum_check << "\t"
             << transition_type << "\n";
    }

    file.close();
}

// ================================================================
// Main scan driver with per-point timeout protection
// ================================================================
int main()
{
    LOGGER(fatal);

    std::ofstream header_file(output_file_name);
    header_file << "lambda_hs\tm_s\tn_valid\tTC\tTN\talpha_n\t"
                << "h_false\ts_false\th_true\ts_true\t"
                << "vacuum_check\ttransition_type\n";
    header_file.close();

    // Scan ranges: m_s in [20, 200] GeV, lambda_hs in [0.1, 1.5]
    
    const int timeout_sec = 30;
    const double bins_lambda_hs = 100;
    const double bins_ms = 100;

    const double lhs_min = 0.1, lhs_max = 2.50;
    const double ms_min  = 20.0, ms_max = 250.0;

    for (double ii = 0; ii < bins_lambda_hs; ii++) {
        const double lambda_hs = lhs_min + (lhs_max - lhs_min) / (bins_lambda_hs - 1.0) * ii;

        for (double jj = 0; jj < bins_ms; jj++) {
            const double m_s = ms_min + (ms_max - ms_min) / (bins_ms - 1.0) * jj;
            pid_t pid = fork();
            if (pid == 0) {
                run_point(lambda_hs, m_s);
                _exit(0);
            } else if (pid > 0) {
                int status = 0;
                int elapsed = 0;
                while (elapsed < timeout_sec) {
                    pid_t res = waitpid(pid, &status, WNOHANG);
                    if (res == pid) break;
                    sleep(1);
                    elapsed++;
                }
                if (elapsed >= timeout_sec) {
                    kill(pid, SIGKILL);
                    waitpid(pid, &status, 0);
                }
            }
        }
    }

    std::cout << "Parameter scan finished. Results saved to " << output_file_name << "\n";
    return 0;
}
