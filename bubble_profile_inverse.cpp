
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>

#include "models/Z2_scalar_singlet_model.hpp"
#include "phase_finder.hpp"
#include "transition_finder.hpp"
#include "action_calculator.hpp"
#include "logger.hpp"

const std::string output_file = "Inverse_Bubble_Profile.dat";

// ================================================================
// USER PARAMETERS: CHANGE ONLY THESE
// ================================================================

const double m_s = 108.283;           // GeV
const double lambda_hs = 0.706061;

const double target_S3_over_T = 140.0;
const double TN_tolerance = 1e-2;

// Path deformation settings
const double PD_rmax = 1e4;
const double PD_xtol = 1e-4;
const double PD_phitol = 1e-4;
const double PD_npoints = 500;

// ================================================================
// INTERPOLATE VEV ALONG A PHASE
// ================================================================

Eigen::VectorXd interpolate_vev(
    const PhaseTracer::Phase& phase, double T)
{
    const auto& Ts = phase.T;
    const auto& Xs = phase.X;

    if (T <= Ts.front()) return Xs.front();
    if (T >= Ts.back()) return Xs.back();

    auto it = std::lower_bound(Ts.begin(), Ts.end(), T);

    std::size_t idx = std::distance(Ts.begin(), it);

    if (idx == 0) return Xs[0];

    double T0 = Ts[idx - 1];
    double T1 = Ts[idx];

    double frac = (T - T0) / (T1 - T0);

    return Xs[idx - 1] + frac * (Xs[idx] - Xs[idx - 1]);
}

// ================================================================
// FIND INVERSE NUCLEATION TEMPERATURE
// ================================================================

bool find_inverse_Tn(
    const PhaseTracer::Transition& tr,
    const EffectivePotential::Z2ScalarSingletModel& model,
    PhaseTracer::ActionCalculator& ac,
    double& TN_out,
    Eigen::VectorXd& true_vac_out,
    Eigen::VectorXd& false_vac_out)
{
    double T_max = std::min(
        tr.true_phase.T.back(),
        tr.false_phase.T.back()
    );

    if (!std::isfinite(tr.TC) || T_max <= tr.TC)
        return false;

    double T_check = tr.TC + 0.05 * (T_max - tr.TC);

    Eigen::VectorXd v1 = interpolate_vev(tr.true_phase, T_check);
    Eigen::VectorXd v2 = interpolate_vev(tr.false_phase, T_check);

    const PhaseTracer::Phase* true_phase;
    const PhaseTracer::Phase* false_phase;

    if (model.V(v1, T_check) < model.V(v2, T_check))
    {
        true_phase = &tr.true_phase;
        false_phase = &tr.false_phase;
    }
    else
    {
        true_phase = &tr.false_phase;
        false_phase = &tr.true_phase;
    }

    auto residual = [&](double T)
    {
        Eigen::VectorXd vt = interpolate_vev(*true_phase, T);
        Eigen::VectorXd vf = interpolate_vev(*false_phase, T);

        if (model.V(vt, T) >= model.V(vf, T))
            return 1e9;

        double S3 = ac.get_action(vt, vf, T);

        if (!std::isfinite(S3) || S3 <= 0.0)
            return 1e9;

        return S3 / T - target_S3_over_T;
    };

    double T_low = tr.TC + 0.01 * (T_max - tr.TC);
    double T_high = T_max - 1e-3;

    const int n_scan = 50;

    double bracket_low = T_low;
    double bracket_high = -1.0;

    for (int i = 1; i <= n_scan; ++i)
    {
        double T = T_low +
            i * (T_high - T_low) / n_scan;

        double f = residual(T);

        if (f < 0.0)
        {
            bracket_high = T;
            break;
        }

        bracket_low = T;
    }

    if (bracket_high < 0.0)
        return false;

    while (bracket_high - bracket_low > TN_tolerance)
    {
        double T_mid = 0.5 * (bracket_low + bracket_high);

        if (residual(T_mid) > 0.0)
            bracket_low = T_mid;
        else
            bracket_high = T_mid;
    }

    TN_out = 0.5 * (bracket_low + bracket_high);

    true_vac_out = interpolate_vev(*true_phase, TN_out);
    false_vac_out = interpolate_vev(*false_phase, TN_out);

    return true;
}

// ================================================================
// GENERATE ONE INVERSE BUBBLE PROFILE
// ================================================================

void generate_inverse_bubble()
{
    // ------------------------------------------------------------
    // 1. INITIALIZE MODEL
    // ------------------------------------------------------------

    EffectivePotential::Z2ScalarSingletModel model;

    model.set_m_s(m_s);
    model.set_lambda_hs(lambda_hs);

    if (!model.check())
    {
        std::cerr << "Invalid model parameters.\n";
        return;
    }

    std::cout << "\n====================================\n";
    std::cout << "INVERSE BUBBLE PROFILE CALCULATION\n";
    std::cout << "====================================\n";

    std::cout << "m_s       = " << m_s << " GeV\n";
    std::cout << "lambda_hs = " << lambda_hs << "\n";

    // ------------------------------------------------------------
    // 2. FIND PHASES
    // ------------------------------------------------------------

    PhaseTracer::PhaseFinder pf(model);
    pf.set_seed(0);

    try
    {
        pf.find_phases();
    }
    catch (const std::exception& e)
    {
        std::cerr << "Phase finding failed: "
                  << e.what() << "\n";
        return;
    }

    // ------------------------------------------------------------
    // 3. INITIALIZE ACTION CALCULATOR
    // ------------------------------------------------------------

    PhaseTracer::ActionCalculator ac(model);

    ac.set_action_calculator(
        PhaseTracer::ActionMethod::PathDeformation
    );

    ac.set_PD_rmax(PD_rmax);
    ac.set_PD_xtol(PD_xtol);
    ac.set_PD_phitol(PD_phitol);
    ac.set_PD_npoints(PD_npoints);

    // ------------------------------------------------------------
    // 4. FIND TRANSITIONS
    // ------------------------------------------------------------

    PhaseTracer::TransitionFinder tf(pf, ac);

    try
    {
        tf.find_transitions();
    }
    catch (const std::exception& e)
    {
        std::cerr << "Transition finding failed: "
                  << e.what() << "\n";
        return;
    }

    auto transitions = tf.get_transitions();

    if (transitions.empty())
    {
        std::cout << "No transitions found.\n";
        return;
    }

    // ------------------------------------------------------------
    // 5. IDENTIFY INVERSE TRANSITION
    // ------------------------------------------------------------

    bool found = false;

    double TC = NAN;
    double TN = NAN;
    double S3 = NAN;

    Eigen::VectorXd true_vac;
    Eigen::VectorXd false_vac;

    for (const auto& tr : transitions)
    {
        if (!std::isfinite(tr.TC) || tr.TC <= 0.0)
            continue;

        if (tr.true_vacuum.size() != 2 ||
            tr.false_vacuum.size() != 2)
            continue;

        Eigen::VectorXd vt;
        Eigen::VectorXd vf;

        double candidate_TN = NAN;

        // Use PhaseTracer nucleation result if available
        if (tr.message == PhaseTracer::SUCCESS &&
            std::isfinite(tr.TN) &&
            tr.TN > tr.TC &&
            tr.true_vacuum_TN.size() == 2 &&
            tr.false_vacuum_TN.size() == 2)
        {
            candidate_TN = tr.TN;

            vt = tr.true_vacuum_TN;
            vf = tr.false_vacuum_TN;
        }
        else
        {
            // Find inverse TN independently
            if (!find_inverse_Tn(
                    tr, model, ac,
                    candidate_TN, vt, vf))
                continue;
        }

        if (candidate_TN <= tr.TC)
            continue;

        // --------------------------------------------------------
        // Make sure true vacuum has lower potential at TN
        // --------------------------------------------------------

        double Vt = model.V(vt, candidate_TN);
        double Vf = model.V(vf, candidate_TN);

        if (Vt > Vf)
            std::swap(vt, vf);

        Vt = model.V(vt, candidate_TN);
        Vf = model.V(vf, candidate_TN);

        if (!(Vt < Vf))
            continue;

        // --------------------------------------------------------
        // Select inverse transition
        // --------------------------------------------------------

        TC = tr.TC;
        TN = candidate_TN;

        true_vac = vt;
        false_vac = vf;

        found = true;
        break;
    }

    if (!found)
    {
        std::cout
            << "No valid inverse nucleation solution found.\n";
        return;
    }

    // ------------------------------------------------------------
    // 6. PRINT TRANSITION INFORMATION
    // ------------------------------------------------------------

    std::cout << "\n========== INVERSE TRANSITION ==========\n";

    std::cout << "Tc = " << TC << " GeV\n";
    std::cout << "Tn = " << TN << " GeV\n";

    std::cout << "\nTrue vacuum at Tn:\n";
    std::cout << "h_true = " << true_vac[0] << "\n";
    std::cout << "s_true = " << true_vac[1] << "\n";

    std::cout << "\nFalse vacuum at Tn:\n";
    std::cout << "h_false = " << false_vac[0] << "\n";
    std::cout << "s_false = " << false_vac[1] << "\n";

    std::cout << "\nDelta V = "
              << model.V(true_vac, TN)
              - model.V(false_vac, TN)
              << "\n";


// ------------------------------------------------------------
// 7. CALCULATE BOUNCE ACTION AND PROFILE USING PATH DEFORMATION
// ------------------------------------------------------------

std::cout << "\nCalculating inverse bubble profile using PathDeformation...\n";

try
{
    // Explicitly select PathDeformation
    ac.set_action_calculator(
        PhaseTracer::ActionMethod::PathDeformation
    );

    // Calculate S3 and perform the PathDeformation calculation
    S3 = ac.get_action(true_vac, false_vac, TN);

    if (!std::isfinite(S3) || S3 <= 0.0)
    {
        std::cerr << "Invalid bounce action.\n";
        return;
    }

    // Extract the radial profile
    PhaseTracer::Profile1D profile =
        ac.get_bubble_profile();

    // Extract the two-field profile corresponding to each radius
    std::vector<Eigen::VectorXd> field_profile =
        ac.get_phi_for_profile();

    // Extract the deformed path in field space
    std::vector<Eigen::VectorXd> tunneling_path =
        ac.get_tunneling_path();

    if (profile.R.size() == 0 || field_profile.empty())
    {
        std::cerr << "Empty bubble profile.\n";
        return;
    }

    if (static_cast<std::size_t>(profile.R.size())
        != field_profile.size())
    {
        std::cerr << "Profile dimension mismatch.\n";
        return;
    }

    if (tunneling_path.empty())
    {
        std::cerr << "Empty deformed tunneling path.\n";
        return;
    }

    std::cout << "\nPathDeformation calculation completed.\n";
    std::cout << "S3 = " << S3 << "\n";
    std::cout << "S3/Tn = " << S3/TN << "\n";
    std::cout << "Radial profile points = "
              << profile.R.size() << "\n";
    std::cout << "Deformed path points = "
              << tunneling_path.size() << "\n";

    // --------------------------------------------------------
    // Check profile endpoints
    // --------------------------------------------------------

    std::cout << "\n========== PROFILE ENDPOINT CHECK ==========\n";

    std::cout << "True vacuum expected:\n";
    std::cout << "h = " << true_vac[0]
              << ", s = " << true_vac[1] << "\n";

    std::cout << "Profile at first radius:\n";
    std::cout << "r = " << profile.R[0]
              << ", h = " << field_profile[0][0]
              << ", s = " << field_profile[0][1] << "\n";

    int last = static_cast<int>(field_profile.size()) - 1;

    std::cout << "Profile at last radius:\n";
    std::cout << "r = " << profile.R[last]
              << ", h = " << field_profile[last][0]
              << ", s = " << field_profile[last][1] << "\n";

    std::cout << "False vacuum expected:\n";
    std::cout << "h = " << false_vac[0]
              << ", s = " << false_vac[1] << "\n";

    // --------------------------------------------------------
    // Save radial profile
    // --------------------------------------------------------

    std::ofstream file(output_file);

    if (!file.is_open())
    {
        std::cerr << "Cannot open output file.\n";
        return;
    }

    file << "# m_s = " << m_s << "\n";
    file << "# lambda_hs = " << lambda_hs << "\n";
    file << "# Tc = " << TC << "\n";
    file << "# Tn = " << TN << "\n";
    file << "# S3 = " << S3 << "\n";
    file << "# S3/Tn = " << S3/TN << "\n";
    file << "# Columns: r h(r) s(r)\n";

    file.precision(12);

    for (std::size_t i = 0; i < field_profile.size(); ++i)
    {
        if (field_profile[i].size() != 2)
        {
            std::cerr << "Unexpected field dimension.\n";
            return;
        }

        file << profile.R[i] << "\t"
             << field_profile[i][0] << "\t"
             << field_profile[i][1] << "\n";
    }

    file.close();

    std::cout << "\nProfile saved to: "
              << output_file << "\n";
}
catch (const std::exception& e)
{
    std::cerr << "PathDeformation calculation failed: "
              << e.what() << "\n";
}

}

// ================================================================
// MAIN
// ================================================================

int main()
{
    LOGGER(fatal);

    generate_inverse_bubble();

    return 0;
}
