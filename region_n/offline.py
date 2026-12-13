"""Offline target reconstruction from a caller-supplied snapshot."""
import json
from pathlib import Path

from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
from qiskit.transpiler import Target, InstructionProperties, QubitProperties
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager


def target_for(data):
    timing=data['timing']
    qs=[QubitProperties(t1=x['t1_s'],t2=x['t2_s'],frequency=x['frequency_hz']) for x in data['qubit_properties']]
    out=Target(num_qubits=data['qubits'],dt=data['dt_s'],qubit_properties=qs,
               concurrent_measurements=data.get('concurrent_measurements'),**timing)
    standard=get_standard_gate_name_mapping()
    skipped=[]
    for k,values in data['instructions'].items():
        op=standard.get(k)
        if op is None or op.num_qubits!=values['num_qubits']:
            skipped.append(k)
            continue
        support={}
        for p in values['properties']:
            q=tuple(p['qargs']) if p['qargs'] is not None else None
            support[q]=None if p['no_properties'] else InstructionProperties(duration=p['duration_s'],error=p['error'])
        out.add_instruction(op,support,name=k)
    assert all(t in out.operation_names for t in ('measure','rz','sx'))
    return out,skipped

def compile_snapshot(qc, path, *, optimization_level=3, seed=7):
    target, skipped = target_for(json.loads(Path(path).read_text()))
    if qc.num_qubits > target.num_qubits:
        raise ValueError("Circuit exceeds offline target capacity")
    manager = generate_preset_pass_manager(target=target,
                                           optimization_level=optimization_level,
                                           seed_transpiler=seed)
    return manager.run(qc), skipped
