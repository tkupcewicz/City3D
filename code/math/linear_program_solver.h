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

#ifndef _MATH_LINEAR_PROGRAM_SOLVER_H_
#define _MATH_LINEAR_PROGRAM_SOLVER_H_


#include "linear_program.h"

#include <vector>


class LinearProgramSolver
{
public:
	enum SolverName {
#ifdef HAS_GUROBI
	    GUROBI,
#endif
#ifdef HAS_HIGHS
	    HIGHS,
#endif
	    SCIP
	};

	typedef ::LinearProgram<double>	LinearProgram;

public:
	LinearProgramSolver() : time_limit_(0.0) {}
	~LinearProgramSolver() {}

	// Sets a wall-clock time limit (in seconds) for a single solve.
	// When the limit is reached, the best feasible solution found so far
	// (if any) is used; without one the solve fails. A value <= 0 keeps
	// the solver defaults (Gurobi: 600 seconds; SCIP: unlimited).
	void set_time_limit(double seconds) { time_limit_ = seconds; }

	// Solves the problem and returns false if fails.
	// NOTE: Gurobi solver recommended.
	//		 The SCIP solver is slower than Gurobi but acceptable.
	bool solve(const LinearProgram* program, SolverName solver);

	// returns the objective value
	// NOTE: result is valid only if the solver succeeded
	double get_objective_value() const { return objective_value_; }

	// returns the result
	// NOTE: (1) result is valid only if the solver succeeds
	//       (2) the result includes all auxiliary variables
	//       (3) for integer variables, you need to round the values
	const std::vector<double>& get_result() const { return result_; }

private:
#ifdef HAS_GUROBI
	bool _solve_GUROBI(const LinearProgram* program);
#endif
#ifdef HAS_HIGHS
	bool _solve_HIGHS(const LinearProgram* program);
#endif
	bool _solve_SCIP(const LinearProgram* program);

private:
	std::vector<double> result_;
	double				objective_value_;
	double				time_limit_;
};

#endif  