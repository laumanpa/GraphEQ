# GraphEQ
## A Graph Neural Network Framework for Multi-Station Earthquake Detection and Source Characterization

### Workflow
1) Extracting noise from real data using extract_noise.py
2) Generating trainig waveforms, using dlf_lf_waveform_generator.py
3) Generating noise training data, using generate_noise.py
4) Training the GNN with gnn_detector.py
5) evaluate the results, using evaluate_gnn.py
