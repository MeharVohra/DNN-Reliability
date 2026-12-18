# Configuration File
---
To describe an NVDLA configuration, a YAML file must be provided.
YAML file are parsed and used at compile-time to define the target architecture.

## Fields

	 name:			-- Configuration name
	 dtype:			-- Datapath precision
	 cbuf:
	  datbuf:
	   size:        -- cbuf size reserved for input features (in Bytes)
	  wtbuf:
	   size:        -- cbuf size reserved for network weights (in Bytes)
	 cmac:
	  batch-size:   -- HW supported max batch size
	  atomic-c:		-- Number of multiplier per HW neuron
	  atomic-k:		-- Number of HW neurons
	 cacc:
	  bitwidth:		-- PSUMs bitwidth in accumulation datapath (only for integer datapaths)
	  size:         -- size of the assembly buffer (in Bytes)
	 sdp:
	  bs:
	   en:			-- SDP BS support
	  bn:
	   en:			-- SDP BN support
	  ew:
	   en:			-- SDP EW support
	 dbb:
	  wordsize:		-- Primary AXI interface bitwidth (DRAM connection)
	  latency:		-- Primary AXI interface latency  (DRAM connection)

### Additional Information on the Post-Processing units
The units BS and BN are identical. Both supports the same operational modes and are also referred as X processors in the SDP online documentation.
The unit EW is instead an implementation of the SDP Y unit.

The units throughput (thpt) refers to the number of parallel hardware units which are internally operating in the corresponding module. E.g., a BS with thpt of 16 will contain 16 parallel ALUs.

### Current Limitations
Many features are currently only partially supported.

*batch size:* current HW-supported max batch size is limited to 1

*sdp luts:* sdp luts are currently not supported.

*sdp units throughput (thpt):* internal FIFOs are not modelled, compilation will adopt the BS thpt.

*missing units:* cdp, bdma, rubik and dbb interfaces are currently not modelled.

### Legacy Specifications
Some additional spec files with the legacy yaml format can be found in the `legacy_nvidia` subfolder.