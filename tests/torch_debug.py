
import os
import sys
import argparse
import yaml

import numpy as np
import torch
from random import randrange, randint
from datetime import datetime

from ..wrapper.wrapper import nvdlaWrap

##############################

MAXBATCH     = 128
MAXCHANNELS  = 2048
MAXHEIGHT    = 32
MAXWIDTH     = 32
MAXWHEIGHT   = 7
MAXWWIDTH    = 7

##############################

units=[
    'top',
    'top.conv',
    'top.conv.cbuf',
    'top.conv.cbuf.datbuf',
    'top.conv.cbuf.wtbuf',
    'top.conv.csc',
    'top.conv.csc.dl',
    'top.conv.csc.wl',
    'top.conv.cmac',
    'top.conv.cacc',
    'top.sdp',
    'top.sdp.bs',
    'top.sdp.bn',
    'top.sdp.ew'
]

layers=[
    'conv',
    'relu',
    'convbias'
]

##############################

def randval(input):
    return randrange(input) if (input > 0) else 0

def isFloat(configfile):
    with open(configfile, 'r') as f:
        config = yaml.load(f, yaml.SafeLoader)
    
    if((config['dat-type'] == 'int8') or (config['dat-type'] == 'int16') or (config['dat-type'] == 'int32')):
        return False
    else:
        return True

def cfgCheck(configfile):
    with open(configfile, 'r') as f:
        config = yaml.load(f, yaml.SafeLoader)
    
    if(config['dat-type'] == config['wt-type']):
        return True
    else:
        return False

def filterArray(batch, filter):
    matches = np.all(batch == filter, axis=tuple(range(1, batch.ndim)))
    return batch[~matches]


##############################

def relu(ftens, ktens=None, bias=None, stride=0, padding=0, dilation=0):
    if((ftens.ndim == 4) or (ftens.ndim == 2)):
        ftens_torch = torch.from_numpy(ftens)
        out_tensor_torch = torch.nn.functional.relu(ftens_torch)
        out_tensor = out_tensor_torch.numpy()
    else:
        raise Exception('Invalid input dimensions')
    
    return out_tensor

def conv(ftens, ktens, bias, stride, padding, dilation):
    if((ftens.ndim != 4) or (ktens.ndim != 4)):
        raise Exception('Invalid input dimensions')
    
    B, C, H, W = ftens.shape
    K,C_, R, S = ktens.shape

    if(C != C_):
        raise Exception('Invalid input dimensions')

    ftens_torch = torch.from_numpy(ftens)
    ktens_torch = torch.from_numpy(ktens)

    otens_torch = torch.nn.functional.conv2d(ftens_torch, ktens_torch, stride=stride, padding=padding, dilation=dilation)

    return otens_torch.numpy()

def convBias(ftens, ktens, bias, stride, padding, dilation):
    if((ftens.ndim != 4) or (ktens.ndim != 4)):
        raise Exception('Invalid input dimensions')
    
    B, C, H, W = ftens.shape
    K,C_, R, S = ktens.shape

    if(C != C_):
        raise Exception('Invalid input dimensions')

    ftens_torch = torch.from_numpy(ftens)
    ktens_torch = torch.from_numpy(ktens)
    bias_torch  = torch.from_numpy(bias)

    otens_torch = torch.nn.functional.conv2d(ftens_torch, ktens_torch, bias=bias_torch, stride=stride, padding=padding, dilation=dilation)

    return otens_torch.numpy()

##############################

def dutRelu(nvdla, ftens, ktens=None, bias=None, stride=0, padding=0, dilation=0, 
            funit='top', fmodel='seu', fstart=0, fstop=0, fnumber=0,
            logfile=''):
    # return nvdla.relu(ftens, funit, fmodel, fstart, fstop, fnumber, logfile)
    return nvdla.relu(ftens, logfile)

def dutConv(nvdla, ftens, ktens, bias=None, stride=(1,1), padding=(0,0), dilation=(1,1),
            funit='top', fmodel='seu', fstart=0, fstop=0, fnumber=0,
            logfile=''):
    # return nvdla.conv(ftens, ktens, stride[1], stride[0], padding[1], padding[0], dilation[1], dilation[0], funit, fmodel, fstart, fstop, fnumber, logfile)
    return nvdla.conv(ftens, ktens, stride, padding, dilation, logfile)

def dutConvBias(nvdla, ftens, ktens, bias, stride=(1,1), padding=(0,0), dilation=(1,1),
            funit='top', fmodel='seu', fstart=0, fstop=0, fnumber=0,
            logfile=''):
    # return nvdla.convBias(ftens, ktens, bias, stride[1], stride[0], padding[1], padding[0], dilation[1], dilation[0], funit, fmodel, fstart, fstop, fnumber, logfile)
    return nvdla.convBias(ftens, ktens, bias, stride, padding, dilation, logfile)


##############################

def testroutine(nvdla, dbgcfg, layerid, dutlayer, dbglayer, squared, stride, padding, dilation, testnum, funit, fstart, fstop, fnumber, seu=False, verbose=False):

    for testit in range(testnum):

        K = randval(MAXCHANNELS-1) +1
        R = randval(MAXWHEIGHT-1) +1
        S = R if squared else (randval(MAXWWIDTH-1) +1)

        B = randval(MAXBATCH-1) +1
        C = (randval(MAXCHANNELS-1) +1) if (layerid != 'relu') else (K)
        H = randval(MAXHEIGHT-R) +R+1
        W = H if squared else (randval(MAXWIDTH-S) +S+1)

        # Input Test Tensors
        with open(dbgcfg, 'r') as f:
            cfg = yaml.load(f, yaml.SafeLoader)

            if (cfg['dat-type'] == 'int8'):
                nptype = np.int8
                lobound = -(2**(8-1))
                upbound = (2**(8-1)) -1
            elif (cfg['dat-type'] == 'int16'):
                nptype = np.int16
                lobound = -(2**(16-1))
                upbound = (2**(16-1)) -1
            elif (cfg['dat-type'] == 'int32'):
                nptype = np.int32
                lobound = -(2**(32-1))
                upbound = (2**(32-1)) -1
            elif (cfg['dat-type'] == 'fp32'):
                nptype = np.float32
                lobound = -10.0
                upbound = 10.0

        if(isFloat(dbgcfg)):
            Fmap = np.random.uniform(lobound, upbound, (B,C,H,W)).astype(nptype)
            Kmap = np.random.uniform(lobound, upbound, (K,C,R,S)).astype(nptype)
            Bias = np.random.uniform(lobound, upbound, K).astype(nptype)
        else:
            Fmap = np.random.randint(lobound, upbound, (B,C,H,W), dtype=nptype)
            Kmap = np.random.randint(lobound, upbound, (K,C,R,S), dtype=nptype)
            Bias = np.random.randint(lobound, upbound, K, dtype=nptype)

        print(f'-I: Feature Tensor Shape {Fmap.shape}')
        print(f'-I: Weight Tensor Shape  {Kmap.shape}')
        print(f'-I: Bias Vector Shape    {Bias.shape}')

        if verbose:
            print('-I: inputs tensor is:')
            print(Fmap)
            if (layerid != 'relu'):
                print('-I: weigths tensor is:')
                print(Kmap)
                print('-I: Bias array is:')
                print(Bias)

        print(f'-I: debug {layerid}')
        golden = dbglayer(Fmap, Kmap, Bias, stride, padding, dilation)

        if not seu:
            print(f'-I: dut {layerid}')
            start  = datetime.now()
            dut    = dutlayer(nvdla, Fmap, Kmap, Bias, stride, padding, dilation, logfile=f'{layerid}{testit}.yaml')
            stop   = datetime.now()

            if((golden.shape == dut.shape) and np.allclose(golden, dut, rtol=args.threshold)):
                print(f'-I: {layerid} 4D test {testit} PASSED (elapsed: {(stop-start).total_seconds()*1000} ms)')
                if verbose:
                    print('-I: output tensor is:')
                    print(dut)
            else:
                if(golden.shape != dut.shape):
                    print(f'-E: Expected tensor of shape {golden.shape}, but received of shape {dut.shape}')
                else:
                    (B,C,H,W) = golden.shape
                    for b in range(B):
                        for c in range(C):
                            if not ((golden[b][c].shape == dut[b][c].shape) and np.allclose(golden[b][c], dut[b][c], rtol=args.threshold)):
                                print(f'-E: First error in sample {b} at channel {c}')
                                print('--------------------------------------------------')
                                print('Golden:')
                                print(golden[0][0])
                                print('...')
                                print(golden[b][c])
                                print('--------------------------------------------------')
                                print('DUT')
                                print(dut[0][0])
                                print('...')
                                print(dut[b][c])
                                print('--------------------------------------------------')
                                print(f'Features Tensor Parameters: {Fmap.shape}')
                                print(f'Weights Tensor Parameters:  {Kmap.shape}')
                                print(f'Golden Tensor Parameters:   {golden.shape}')
                                print(f'DUT Tensor Parameters:      {dut.shape}')
                                print('--------------------------------------------------')
                                print(f'-E: {layerid} 4D test {testit} FAILED')
                                sys.exit('-E: DEBUG  FAILED')
        else:
            print(f'-I: dut {layerid} seu')
            start  = datetime.now()
            dut    = dutlayer(nvdla, Fmap, Kmap, Bias, stride, padding, dilation, funit, 'seu', fstart, fstop, fnumber, logfile=f'{layerid}{testit}.yaml')
            stop   = datetime.now()

            if(dut[0].shape != golden.shape):
                print(f'-E: Expected tensors of shape {golden.shape}, but received of shape {dut[0].shape}')
                print(f'-E: {layerid} 4D test {testit} FAILED')
                sys.exit('-E: DEBUG  FAILED')
            
            if(dut.shape[0] != fnumber):
                print(f'-E: Expected tensors with {fnumber} outputs, but received of {dut.shape[0]} outputs')
                print(f'-E: {layerid} 4D test {testit} FAILED')
                sys.exit('-E: DEBUG  FAILED')

            dut = filterArray(dut, golden)
            errors = dut.shape[0]
            print(f'-I(test {testit}): injected {errors} errors over {args.fnumber} runs')

            numErrors = np.sum(dut, axis=tuple(range(1, golden.ndim)))
            print(f'-I(test {testit}): printing errors:', numErrors)

##############################

parser = argparse.ArgumentParser()

parser.add_argument('--layer', type=str, default='conv', choices=layers, help='Tested Layer')
parser.add_argument('--squared', action='store_true', help='Squared Inputs')
parser.add_argument('--stride', type=int, default=1, help='Convolution Stride')
parser.add_argument('--padding', type=int, default=0, help='Convolution Padding')
parser.add_argument('--dilation', type=int, default=1, help='Convolution Dilation')
parser.add_argument('--testnum', type=int, default=1, help='Set number of tests')
parser.add_argument('--threshold', type=float, default=1e-1, help='Set maximum error tolerance in output check')
parser.add_argument('--verbose', action='store_true', help='Verbose Testing')
parser.add_argument('--config', help='Config identifier file')
parser.add_argument('--profiler', action='store_true', help='Test profilation options')
parser.add_argument('--saf', action='store_true', help='Test stuck-at fault options')
parser.add_argument('--seu', action='store_true', help='Test single-event upset options')
parser.add_argument('--fnumber', type=int, default=1, help='Number of injected fault')
parser.add_argument('--funit', type=str, default='top', choices=units, help='Injected fault unit')
parser.add_argument('--fstart', type=int, default=0, help='Start of injection window')
parser.add_argument('--fstop', type=int, default=0, help='End of injection window')

args = parser.parse_args()

if (args.saf and args.seu):
    print('Cannot test seu and saf at the same time')
    parser.print_help()
    sys.exit(2)

##############################

pid = os.getpid()

dbgcfg = os.path.join(os.path.dirname(__file__), '..', 'specs', 'debug_int8.yaml')

if args.config is not None:
    dbgcfg = args.config

if not os.path.isfile(dbgcfg):
    print(f'Configuration File {dbgcfg} does not exists')
    sys.exit('-E: DEBUG  FAILED')

if not cfgCheck(dbgcfg):
    print(f'Configuration File {dbgcfg} has unmatching wt and dat data types (feature not supported)')
    sys.exit('-E: DEBUG  FAILED')

print(f'\n-I: NVDLASIM Debug')
print(f'-I: PID = {pid}')
print(f'-I: Debug Config = {dbgcfg}')

##############################

# Init NVDLA
if(args.profiler):
    nvdla = nvdlaWrap(dbgcfg, profiler=True)
else:
    nvdla = nvdlaWrap(dbgcfg)

if args.verbose:
    print('-I: Debugging configuration:')
    print(nvdla)

##############################

nvdla.nvdla.clear_faults()

if args.saf:
    sa0num = 0
    sa1num = 0
    for i in range(args.fnumber):
        if randint(0, 1) == 0:
            sa0num += 1
        else:
            sa1num += 1
    nvdla.nvdla.inject(fault_loc=args.funit, fault_model='sa0', fault_number=sa0num)
    nvdla.nvdla.inject(fault_loc=args.funit, fault_model='sa1', fault_number=sa1num)

##############################

if args.layer == 'relu':
    testroutine(nvdla, dbgcfg, args.layer, dutRelu, relu, args.squared, (args.stride, args.stride), (args.padding, args.padding), (args.dilation, args.dilation), args.testnum, args.funit, args.fstart, args.fstop, args.fnumber, args.seu, args.verbose)

elif args.layer == 'conv':
    testroutine(nvdla, dbgcfg, args.layer, dutConv, conv, args.squared, (args.stride, args.stride), (args.padding, args.padding), (args.dilation, args.dilation), args.testnum, args.funit, args.fstart, args.fstop, args.fnumber, args.seu, args.verbose)

elif args.layer == 'convbias':
    testroutine(nvdla, dbgcfg, args.layer, dutConvBias, convBias, args.squared, (args.stride, args.stride), (args.padding, args.padding), (args.dilation, args.dilation), args.testnum, args.funit, args.fstart, args.fstop, args.fnumber, args.seu, args.verbose)
else:
    print(f'Unsupported Layer: {args.layer}')
    sys.exit(2)

##############################

print('-I: ALL TESTS PASSED')
