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


// ================================================================
// Output file
// ================================================================

const std::string output_file_name =
    "Z2ScalarSingletModel_Results.txt";


// ================================================================
// Run one parameter point
// ================================================================

void run_point(double lambda_hs, double m_s)
{
    EffectivePotential::Z2ScalarSingletModel model;

    model.set_m_s(m_s);
    model.set_lambda_hs(lambda_hs);


    // ============================================================
    // Check model constraints
    // ============================================================

    if(!model.check())
    {
        return;
    }


    // ============================================================
    // Find phases
    // ============================================================

    PhaseTracer::PhaseFinder pf(model);

    pf.set_seed(0);
    pf.set_check_hessian_singular(false);

    try
    {
        pf.find_phases();
    }
    catch(...)
    {
        return;
    }


    // ============================================================
    // Number of phases
    // ============================================================

    std::cout
        << "lambda_hs = " << lambda_hs
        << ", m_s = " << m_s
        << std::endl;


    // ============================================================
    // Action calculator
    // ============================================================

    PhaseTracer::ActionCalculator ac(model);


    // ============================================================
    // Transition finder
    // ============================================================

    PhaseTracer::TransitionFinder tf(pf, ac);

    try
    {
        tf.find_transitions();
    }
    catch(...)
    {
        return;
    }


    // ============================================================
    // Get all transitions
    // ============================================================

    auto transitions = tf.get_transitions();


    // ============================================================
    // Open output file
    // ============================================================

    std::ofstream file(
        output_file_name,
        std::ios::app
    );

    if(!file.is_open())
    {
        std::cerr
            << "Could not open output file\n";

        return;
    }


    // ============================================================
    // No transitions
    // ============================================================

    if(transitions.empty())
    {
        file
            << lambda_hs << "\t"
            << m_s << "\n";

        file.close();
        return;
    }


    // ============================================================
    // Count valid transitions
    // ============================================================

    std::size_t n_valid_transitions = 0;

    for(const auto &tr : transitions)
    {
        if(tr.message != PhaseTracer::SUCCESS)
            continue;

        if(!std::isfinite(tr.TN))
            continue;

        if(tr.TN <= 0)
            continue;

        if(tr.true_vacuum.size() != 2 ||
           tr.false_vacuum.size() != 2)
            continue;

        if(tr.true_vacuum_TN.size() != 2 ||
           tr.false_vacuum_TN.size() != 2)
            continue;

        if(!std::isfinite(tr.TC))
            continue;

        n_valid_transitions++;
    }


    // ============================================================
    // No valid transitions
    // ============================================================

    if(n_valid_transitions == 0)
    {
        file
            << lambda_hs << "\t"
            << m_s << "\n";

        file.close();
        return;
    }


    // ============================================================
    // Write EVERY valid transition
    // ============================================================

    for(const auto &tr : transitions)
    {
        // --------------------------------------------------------
        // Basic validity checks
        // --------------------------------------------------------

        if(tr.message != PhaseTracer::SUCCESS)
            continue;

        if(!std::isfinite(tr.TN))
            continue;

        if(tr.TN <= 0)
            continue;

        if(!std::isfinite(tr.TC))
            continue;

        if(tr.true_vacuum.size() != 2 ||
           tr.false_vacuum.size() != 2)
            continue;

        if(tr.true_vacuum_TN.size() != 2 ||
           tr.false_vacuum_TN.size() != 2)
            continue;


        // ========================================================
        // Calculate potentials at TN
        // ========================================================

        double V1 =
            model.V(tr.true_vacuum_TN, tr.TN);

        double V2 =
            model.V(tr.false_vacuum_TN, tr.TN);

        double dV = V1 - V2;


        // ========================================================
        // Potential tolerance
        // ========================================================

        const double V_ABS_TOL = 1.0e-6;
        const double V_REL_TOL = 1.0e-8;

        double Vscale =
            std::max(std::abs(V1), std::abs(V2));

        double Vtol =
            std::max(
                V_ABS_TOL,
                V_REL_TOL * Vscale
            );


        // ========================================================
        // Determine physical true / false vacuum
        //
        // Lower potential = true vacuum
        // Higher potential = false vacuum
        // ========================================================

        double h_true_phys;
        double s_true_phys;

        double h_false_phys;
        double s_false_phys;

        std::string vacuum_check;


        if(dV < -Vtol)
        {
            // PhaseTracer true label agrees with potential

            h_true_phys =
                tr.true_vacuum_TN[0];

            s_true_phys =
                tr.true_vacuum_TN[1];

            h_false_phys =
                tr.false_vacuum_TN[0];

            s_false_phys =
                tr.false_vacuum_TN[1];

            vacuum_check =
                "OK";
        }

        else if(dV > Vtol)
        {
            // PhaseTracer labels are reversed
            // Swap them for physical classification

            h_true_phys =
                tr.false_vacuum_TN[0];

            s_true_phys =
                tr.false_vacuum_TN[1];

            h_false_phys =
                tr.true_vacuum_TN[0];

            s_false_phys =
                tr.true_vacuum_TN[1];

            vacuum_check =
                "LABEL_REVERSED";
        }

        else
        {
            // Potentials too close to distinguish reliably

            h_true_phys = NAN;
            s_true_phys = NAN;

            h_false_phys = NAN;
            s_false_phys = NAN;

            vacuum_check =
                "DEGENERATE";
        }


        // ========================================================
        // Require genuine nucleation
        //
        // We want TN < TC.
        // ========================================================

        bool valid_nucleation =
            (tr.TN < tr.TC);


        // ========================================================
        // EW classification
        // ========================================================

        const double H_ZERO   = 1.0;
        const double H_BROKEN = 10.0;

        std::string transition_type;


        if(!valid_nucleation)
        {
            transition_type =
                "NO_VALID_NUCLEATION";
        }

        else if(vacuum_check == "DEGENERATE")
        {
            transition_type =
                "DEGENERATE";
        }

        else if(std::abs(h_false_phys) < H_ZERO &&
                std::abs(h_true_phys) > H_BROKEN)
        {
            // h: 0 -> nonzero
            //
            // Normal/direct EW breaking

            transition_type =
                "DIRECT_EW";
        }

        else if(std::abs(h_false_phys) > H_BROKEN &&
                std::abs(h_true_phys) < H_ZERO)
        {
            // h: nonzero -> 0
            //
            // Inverse EW transition

            transition_type =
                "INVERSE_EW";
        }

        else
        {
            transition_type =
                "NOT_EW";
        }


        // ========================================================
        // Write complete row
        // ========================================================

        file
            << lambda_hs << "\t"
            << m_s << "\t"

            // Number of phases found

            // Analytic Tc
            << model.get_TC_from_expression() << "\t"

            // Analytic VEVs
            << model.get_vh_from_expression() << "\t"
            << model.get_vs_from_expression() << "\t"

            // PhaseTracer Tc
            << tr.TC << "\t"

            // PhaseTracer true vacuum at Tc
            << tr.true_vacuum[0] << "\t"
            << tr.true_vacuum[1] << "\t"

            // PhaseTracer false vacuum at Tc
            << tr.false_vacuum[0] << "\t"
            << tr.false_vacuum[1] << "\t"

            // Nucleation temperature
            << tr.TN << "\t"

            // PhaseTracer true vacuum at TN
            << h_true_phys << "\t"
            << s_true_phys << "\t"

            // PhaseTracer false vacuum at TN
            << h_false_phys << "\t"
            << s_false_phys << "\t"

            // Potentials at TN
            << V1 << "\t"
            << V2 << "\t"
            << dV << "\t"

            // Vacuum consistency
            << vacuum_check << "\t"

            // Final EW classification
            << transition_type <<"\t"
            << model.alpha(tr.true_vacuum_TN,tr.false_vacuum_TN,tr.TN)

            << "\n";
    }


    file.close();
}


// ================================================================
// Main scan
// ================================================================

int main()
{
    LOGGER(fatal);


    // ============================================================
    // Header
    // ============================================================

    std::ofstream header(output_file_name);

    header
        << "lambda_hs\t"
        << "m_s\t"

        << "Tc_EX\t"
        << "vh_EX\t"
        << "vs_EX\t"

        << "Tc_PT\t"

        << "vh_true_Tc\t"
        << "vs_true_Tc\t"

        << "vh_false_Tc\t"
        << "vs_false_Tc\t"

        << "TN\t"

        << "vh_true_TN\t"
        << "vs_true_TN\t"

        << "vh_false_TN\t"
        << "vs_false_TN\t"

        << "V1_1\t"
        << "V2_2\t"
        << "dV\t"

        << "vacuum_check\t"
        << "transition_type\t"
        << "alpha\t"
        << "\n";


    header.close();


    // ============================================================
    // Scan resolution
    // ============================================================

    const double bins_lambda_hs = 100;
    const double bins_ms = 100;


    // ============================================================
    // Parameter scan
    // ============================================================

    for(double ii = 0;
        ii < bins_lambda_hs;
        ii++)
    {
        for(double jj = 0;
            jj < bins_ms;
            jj++)
        {

            // ----------------------------------------------------
            // Parameter ranges
            // ----------------------------------------------------

            double lambda_hs =
                0.5 +
                (2.5 - 0.5)
                / (bins_lambda_hs - 1)
                * ii;


            double m_s =
                20.0 +
                (250.0 - 20.0)
                / (bins_ms - 1)
                * jj;


            // ----------------------------------------------------
            // Isolate each point
            // ----------------------------------------------------

            pid_t pid = fork();


            if(pid == 0)
            {
                run_point(
                    lambda_hs,
                    m_s
                );

                _exit(0);
            }

            else if(pid > 0)
            {
                int status;

                waitpid(
                    pid,
                    &status,
                    0
                );


                if(WIFSIGNALED(status))
                {
                    std::cerr
                        << "Skipped unstable point "
                        << "lambda_hs="
                        << lambda_hs
                        << " m_s="
                        << m_s
                        << "\n";
                }
            }

            else
            {
                std::cerr
                    << "fork failed\n";
            }
        }
    }


    return 0;
}