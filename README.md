# NVDLA-EMBER: EMBER-based NVDLA Simulator

This repository contains an EMBER-based NVDLA simulator.
The C++ simulator can be further wrapped into a python module so to easily integrate it with major python DNN framework.

## Requirements

The following packages are required to compile the simulator.

	python-dev
	yaml-cpp

## Building

To build the NVDLA simulator as a standalone unit:

	mkdir build
	cd build
	cmake .. -DCMAKE_BUILD_TYPE=Release
	make pynvdla

This will compile all the available targets.
This include both multiple debug targets and the python module too.
The compiled python module can be easily imported by running: `import pynvdla`.

Alternatively, the `pynvdla` module can be directly installed in your python environment with:

	pip install .

## Running Debug Classes

The C++ components can be independently tested with:

	mkdir build
	cd build
	cmake .. -DCMAKE_BUILD_TYPE=Debug
	make
	make test

## Running Python Debug Scripts

Two python debug scripts are also available in the `<TOP>/scripts/` folder.

	scripts/debug.py     -- functional debugging unit
	scripts/leakcheck.py -- debug unit for memory leaks

## NVDLA Python Module

Example interaction with the `pynvdla` module:

```python
import pynvdla

# Init simulator from an architectural SPEC file
nvdlasim = pynvdla.nvdla(spec_file)

# Run a RELU on the simulator
out = nvdlasim.relu(act)

# Run a Convolution (without Bias) on the simulator
out = nvdlasim.conv(act, weights, stridex, stridey, paddingx, paddingy, dilationx, dilationy)

# Run a Convolution (with Bias) on the simulator
out = nvdlasim.convBias(act, weights, bias, stridex, stridey, paddingx, paddingy, dilationx, dilationy)
```

## NVDLA SPEC file

To initialize the NVDLA simulator, you are required to provide an architectural specification (SPEC) file.
The NVDLA SPEC file is a YAML file containing several simulator and architectural configuration parameters.
Example SPEC files are contained into the `<TOP>/specs/` folder.

## Repository Structure

	src/            -- Main source folder
	scripts/        -- python scripts
	specs/          -- example configuration yaml files
