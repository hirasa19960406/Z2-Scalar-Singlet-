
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

const std::string output_file = "Direct_Bubble_Profile.dat";

// ================================================================
// USER PARAMETERS: CHANGE ONLY THESE
// ================================================================

const double m_s = 75.75;           // GeV
const double lambda_hs = 0.541;

// Path deformation settings
const double PD_rmax = 1e4;
const double PD_xtol = 1e-4;
const double PD_phitol = 1e-4;
const double PD_npoints = 500;

// ================================================================
// GENERATE ONE DIRECT BUBBLE PROFILE
// ================================================================

void generate_direct_bubble()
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
    std::cout << "DIRECT BUBBLE PROFILE CALCULATION\n";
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
    // 5. IDENTIFY DIRECT TRANSITION
    // ------------------------------------------------------------

    bool found = false;

    double TC = NAN;
    double TN = NAN;
    double S3 = NAN;

    Eigen::VectorXd true_vac;
    Eigen::VectorXd false_vac;

    for (const auto& tr : transitions)
    {
        // Require a successful direct nucleation solution.

        if (tr.message != PhaseTracer::SUCCESS)
            continue;

        if (!std::isfinite(tr.TC) ||
            !std::isfinite(tr.TN))
            continue;

        // Direct transition: Tn < Tc

        if (tr.TN >= tr.TC)
            continue;

        if (tr.true_vacuum_TN.size() != 2 ||
            tr.false_vacuum_TN.size() != 2)
            continue;

        Eigen::VectorXd vt = tr.true_vacuum_TN;
        Eigen::VectorXd vf = tr.false_vacuum_TN;

        // --------------------------------------------------------
        // Check true and false vacuum ordering at Tn
        // --------------------------------------------------------

        double Vt = model.V(vt, tr.TN);
        double Vf = model.V(vf, tr.TN);

        if (Vt > Vf)
            std::swap(vt, vf);

        Vt = model.V(vt, tr.TN);
        Vf = model.V(vf, tr.TN);

        if (!(Vt < Vf))
            continue;

        // --------------------------------------------------------
        // Select direct transition
        // --------------------------------------------------------

        TC = tr.TC;
        TN = tr.TN;

        true_vac = vt;
        false_vac = vf;

        found = true;
        break;
    }

    if (!found)
    {
        std::cout
            << "No valid direct nucleation solution found.\n";
        return;
    }

    // ------------------------------------------------------------
    // 6. PRINT TRANSITION INFORMATION
    // ------------------------------------------------------------

    std::cout << "\n========== DIRECT TRANSITION ==========\n";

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
    // 7. CALCULATE BOUNCE ACTION AND PROFILE
    // ------------------------------------------------------------

    std::cout
        << "\nCalculating direct bubble profile using PathDeformation...\n";

    try
    {
        ac.set_action_calculator(
            PhaseTracer::ActionMethod::PathDeformation
        );

        // Calculate bounce action at PhaseTracer nucleation temperature

        S3 = ac.get_action(true_vac, false_vac, TN);

        if (!std::isfinite(S3) || S3 <= 0.0)
        {
            std::cerr << "Invalid bounce action.\n";
            return;
        }

        // Extract radial profile

        PhaseTracer::Profile1D profile =
            ac.get_bubble_profile();

        // Extract two-field profile

        std::vector<Eigen::VectorXd> field_profile =
            ac.get_phi_for_profile();

        // Extract deformed tunneling path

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

        // --------------------------------------------------------
        // PROFILE INFORMATION
        // --------------------------------------------------------

        std::cout << "\nPathDeformation calculation completed.\n";

        std::cout << "S3 = " << S3 << "\n";
        std::cout << "S3/Tn = " << S3 / TN << "\n";

        std::cout << "Radial profile points = "
                  << profile.R.size() << "\n";

        std::cout << "Deformed path points = "
                  << tunneling_path.size() << "\n";

        // --------------------------------------------------------
        // 8. CHECK PROFILE ENDPOINTS
        // --------------------------------------------------------

        std::cout
            << "\n========== PROFILE ENDPOINT CHECK ==========\n";

        std::cout << "True vacuum expected:\n";

        std::cout << "h = " << true_vac[0]
                  << ", s = " << true_vac[1] << "\n";

        std::cout << "\nProfile at first radius:\n";

        std::cout << "r = " << profile.R[0]
                  << ", h = " << field_profile[0][0]
                  << ", s = " << field_profile[0][1] << "\n";

        int last = static_cast<int>(field_profile.size()) - 1;

        std::cout << "\nProfile at last radius:\n";

        std::cout << "r = " << profile.R[last]
                  << ", h = " << field_profile[last][0]
                  << ", s = " << field_profile[last][1] << "\n";

        std::cout << "\nFalse vacuum expected:\n";

        std::cout << "h = " << false_vac[0]
                  << ", s = " << false_vac[1] << "\n";

        // --------------------------------------------------------
        // 9. SAVE RADIAL PROFILE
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
        file << "# S3/Tn = " << S3 / TN << "\n";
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

    generate_direct_bubble();

    return 0;
}
