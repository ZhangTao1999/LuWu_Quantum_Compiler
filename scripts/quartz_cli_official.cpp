#include "quartz/tasograph/substitution.h"
#include "quartz/tasograph/tasograph.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace quartz;

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <in.qasm> <out.qasm> <eqset.json> <timeout_sec> [use_rm=1]\n";
    return 2;
  }
  const std::string input_fn = argv[1];
  const std::string output_fn = argv[2];
  const std::string eqset_fn = argv[3];
  const double timeout_sec = std::atof(argv[4]);
  const bool use_rm = (argc >= 6) ? (std::atoi(argv[5]) != 0) : true;

  ParamInfo param_info;
  std::vector<GateType> gset;
  if (eqset_fn.find("Clifford_T") != std::string::npos ||
      eqset_fn.find("clifford_plus_t") != std::string::npos) {
    gset = {GateType::input_qubit, GateType::input_param, GateType::cx,
            GateType::h, GateType::t, GateType::tdg, GateType::x,
            GateType::add};
  } else {
    gset = {GateType::input_qubit, GateType::input_param, GateType::cx,
            GateType::h, GateType::rz, GateType::x, GateType::add};
  }
  Context ctx(gset, /*num_qubits=*/3, &param_info);

  EquivalenceSet eqs;
  bool loaded = eqs.load_json(&ctx, eqset_fn, /*from_verifier=*/false);
  if (!loaded) {
    loaded = eqs.load_json(&ctx, eqset_fn, /*from_verifier=*/true);
  }
  if (!loaded) {
    std::cerr << "ERROR: Failed to load ECC set: " << eqset_fn << "\n";
    return 3;
  }

  auto t_load0 = std::chrono::steady_clock::now();
  auto graph = Graph::from_qasm_file(&ctx, input_fn);
  if (!graph) {
    std::cerr << "ERROR: Failed to parse QASM: " << input_fn << "\n";
    return 4;
  }
  const int in_gates = graph->gate_count();

  auto t0 = std::chrono::steady_clock::now();
  if (use_rm && eqset_fn.find("Clifford_T") == std::string::npos &&
      eqset_fn.find("clifford_plus_t") == std::string::npos) {
    graph->rotation_merging(GateType::rz);
    graph->constant_and_rotation_elimination();
  }
  const int rm_gates = graph->gate_count();

  OptimizerSearchOptions sopts;
  sopts.compress_candidates = true;
  auto graph_opt =
      graph->optimize(&ctx, eqs, "circ", /*print_message=*/false,
                      /*cost_function=*/nullptr, /*cost_upper_bound=*/-1.0,
                      /*timeout=*/timeout_sec, "", sopts);
  auto t1 = std::chrono::steady_clock::now();
  if (!graph_opt) {
    std::cerr << "ERROR: Quartz optimize() returned null graph for: "
              << input_fn << "\n";
    return 5;
  }

  std::ofstream fout(output_fn);
  if (!fout) {
    std::cerr << "ERROR: Failed to open output QASM for writing: "
              << output_fn << "\n";
    return 6;
  }
  fout << graph_opt->to_qasm(/*print_result=*/false, /*print_guid=*/false,
                             /*param_precision=*/15);
  fout.close();
  if (!fout) {
    std::cerr << "ERROR: Failed while writing output QASM: " << output_fn
              << "\n";
    return 6;
  }

  double load_ms =
      std::chrono::duration<double, std::milli>(t0 - t_load0).count();
  double opt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::cout << "QUARTZ_OK in_gates=" << in_gates << " rm_gates=" << rm_gates
            << " out_gates=" << graph_opt->gate_count()
            << " load_ms=" << load_ms << " opt_ms=" << opt_ms << "\n";
  return 0;
}
