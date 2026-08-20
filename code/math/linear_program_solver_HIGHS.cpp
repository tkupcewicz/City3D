/*
Copyright (C) 2017  Liangliang Nan
https://3d.bk.tudelft.nl/liangliang/ - liangliang.nan@gmail.com

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
*/

#ifdef HAS_HIGHS

#include "linear_program_solver.h"

#include "Highs.h"

#include <cfloat>
#include <iostream>


bool LinearProgramSolver::_solve_HIGHS(const LinearProgram* program) {
	try {
		typedef Variable<double>			Variable;
		typedef LinearExpression<double>	Objective;
		typedef LinearConstraint<double>	Constraint;

		const std::vector<Variable>& variables = program->variables();
		if (variables.empty()) {
			std::cerr << "variable set is empty" << std::endl;
			return false;
		}

		HighsLp lp;
		lp.num_col_ = static_cast<HighsInt>(variables.size());
		lp.sense_ = (program->objective_sense() == LinearProgram::MINIMIZE)
			? ObjSense::kMinimize : ObjSense::kMaximize;

		// variables: bounds and integrality. Bound::get_double_bounds always
		// yields usable [lb, ub] (unset sides are +/-DBL_MAX).
		lp.col_lower_.resize(variables.size());
		lp.col_upper_.resize(variables.size());
		lp.integrality_.resize(variables.size());
		bool has_integer = false;
		for (std::size_t i = 0; i < variables.size(); ++i) {
			const Variable& var = variables[i];
			double lb, ub;
			var.get_double_bounds(lb, ub);
			lp.col_lower_[i] = (lb <= -DBL_MAX) ? -kHighsInf : lb;
			lp.col_upper_[i] = (ub >= DBL_MAX) ? kHighsInf : ub;
			if (var.variable_type() == Variable::CONTINUOUS)
				lp.integrality_[i] = HighsVarType::kContinuous;
			else { // INTEGER or BINARY (binary bounds are set by the Variable ctor)
				lp.integrality_[i] = HighsVarType::kInteger;
				has_integer = true;
			}
		}

		// objective
		lp.col_cost_.assign(variables.size(), 0.0);
		const Objective& objective = program->objective();
		for (const auto& entry : objective.coefficients())
			lp.col_cost_[entry.first] = entry.second;

		// constraints as a row-wise matrix
		const std::vector<Constraint>& constraints = program->constraints();
		lp.num_row_ = static_cast<HighsInt>(constraints.size());
		lp.row_lower_.resize(constraints.size());
		lp.row_upper_.resize(constraints.size());
		lp.a_matrix_.format_ = MatrixFormat::kRowwise;
		lp.a_matrix_.start_.clear();
		lp.a_matrix_.start_.push_back(0);
		for (std::size_t i = 0; i < constraints.size(); ++i) {
			const Constraint& cstr = constraints[i];
			double lb, ub;
			cstr.get_double_bounds(lb, ub);
			lp.row_lower_[i] = (lb <= -DBL_MAX) ? -kHighsInf : lb;
			lp.row_upper_[i] = (ub >= DBL_MAX) ? kHighsInf : ub;
			for (const auto& entry : cstr.coefficients()) {
				lp.a_matrix_.index_.push_back(static_cast<HighsInt>(entry.first));
				lp.a_matrix_.value_.push_back(entry.second);
			}
			lp.a_matrix_.start_.push_back(static_cast<HighsInt>(lp.a_matrix_.index_.size()));
		}
		if (!has_integer)
			lp.integrality_.clear();

		Highs highs;
		highs.setOptionValue("output_flag", false);
		// consistent with the SCIP backend: the objective weights are
		// heuristic quality measures, proving a tighter gap is wasted time
		highs.setOptionValue("mip_rel_gap", 1e-2);
		if (time_limit_ > 0)
			highs.setOptionValue("time_limit", time_limit_);

		if (highs.passModel(lp) != HighsStatus::kOk) {
			std::cerr << "failed passing the model to HiGHS" << std::endl;
			return false;
		}
		const HighsStatus run_status = highs.run();
		if (run_status == HighsStatus::kError) {
			std::cerr << "HiGHS terminated with an error" << std::endl;
			return false;
		}

		const HighsModelStatus model_status = highs.getModelStatus();
		const HighsInfo& info = highs.getInfo();
		const bool has_solution =
			info.primal_solution_status == kSolutionStatusFeasible;

		switch (model_status) {
		case HighsModelStatus::kOptimal:
			break;
		case HighsModelStatus::kTimeLimit:
			if (has_solution)
				std::cerr << "time limit (" << time_limit_ << " sec) reached; using the best solution found so far" << std::endl;
			else
				std::cerr << "time limit (" << time_limit_ << " sec) reached without a feasible solution" << std::endl;
			break;
		case HighsModelStatus::kInfeasible:
			std::cerr << "model was infeasible" << std::endl;
			break;
		case HighsModelStatus::kUnbounded:
			std::cerr << "model was unbounded" << std::endl;
			break;
		case HighsModelStatus::kUnboundedOrInfeasible:
			std::cerr << "model was either infeasible or unbounded" << std::endl;
			break;
		default:
			break;
		}

		if (!has_solution)
			return false;

		objective_value_ = info.objective_function_value;
		const HighsSolution& sol = highs.getSolution();
		result_.assign(sol.col_value.begin(), sol.col_value.end());
		return true;
	}
	catch (std::exception& e) {
		std::cerr << "Error code = " << e.what() << std::endl;
	}
	catch (...) {
		std::cerr << "Exception during optimization" << std::endl;
	}
	return false;
}

#endif // HAS_HIGHS
