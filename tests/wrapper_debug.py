
import os
import sys
import argparse
import yaml
import csv
import numpy as np
import pandas as pd
import torch
from random import randrange, randint
from datetime import datetime
from scipy import stats

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from wrapper.wrapper import nvdlaWrap

##############################

MAXBATCH     = 64
MAXCHANNELS  = 256
MAXHEIGHT    = 8
MAXWIDTH     = 8
MAXWHEIGHT   = 5
MAXWWIDTH    = 5
MAXSTRIDE    = 3
MAXPADDING   = 3
MAXDILATION  = 3

##############################

units=[
    'top',
    'top.conv',
    'top.conv.cdma',
    'top.conv.cbuf',
    'top.conv.cbuf.datbuf',
    'top.conv.cbuf.wtbuf',
    'top.conv.csb',
    'top.conv.csc',
    'top.conv.dl',
    'top.conv.wl',
    'top.conv.cmac',
    'top.conv.cacc',
    'top.conv.dbuf',
    'top.sdp',
    'top.sdp.csb',
    'top.sdp.core'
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

    ftens_torch = torch.from_numpy(ftens).to(torch.float32)
    ktens_torch = torch.from_numpy(ktens).to(torch.float32)



    otens_torch = torch.nn.functional.conv2d(ftens_torch, ktens_torch, stride=stride, padding=padding, dilation=dilation)

    return otens_torch.to(ftens_torch.dtype).numpy()

def convBias(ftens, ktens, bias, stride, padding, dilation):
    if((ftens.ndim != 4) or (ktens.ndim != 4)):
        raise Exception('Invalid input dimensions')
    
    B, C, H, W = ftens.shape
    K,C_, R, S = ktens.shape

    if(C != C_):
        raise Exception('Invalid input dimensions')

    ftens_torch = torch.from_numpy(ftens).to(torch.float32)
    ktens_torch = torch.from_numpy(ktens).to(torch.float32)
    bias_torch  = torch.from_numpy(bias).to(torch.float32)

    otens_torch = torch.nn.functional.conv2d(ftens_torch, ktens_torch, bias=bias_torch, stride=stride, padding=padding, dilation=dilation)

    return otens_torch.numpy()

##############################

def dutRelu(nvdla, ftens, ktens=None, bias=None, stride=0, padding=0, dilation=0, 
            funit='top', seu=False, ftile=(0,0,0), fstart=0, fstop=0, fnumber=0,
            logfile=''):
    if(seu):
        return nvdla.relu(ftens, seu=True, ftile=ftile, fstart=fstart, fstop=fstop, fnumber=fnumber, funit=funit, logfile=logfile)
    else:
        return nvdla.relu(ftens, logfile=logfile)

def dutConv(nvdla, ftens, ktens, bias=None, stride=(1,1), padding=(0,0), dilation=(1,1),
            funit='top', seu=False, ftile=(0,0,0), fstart=0, fstop=0, fnumber=0,
            logfile=''):
    if(seu):
        return nvdla.conv(ftens, ktens, stride=stride, padding=padding, dilation=dilation, seu=True, ftile=ftile, fstart=fstart, fstop=fstop, fnumber=fnumber, funit=funit, logfile=logfile)
    else:
        return nvdla.conv(ftens, ktens, stride=stride, padding=padding, dilation=dilation, logfile=logfile)

def dutConvBias(nvdla, ftens, ktens, bias, stride=(1,1), padding=(0,0), dilation=(1,1),
            funit='top', seu=False, ftile=(0,0,0), fstart=0, fstop=0, fnumber=0,
            logfile=''):
    if(seu):
        return nvdla.convBias(ftens, ktens, bias, stride=stride, padding=padding, dilation=dilation, seu=True, ftile=ftile, fstart=fstart, fstop=fstop, fnumber=fnumber, funit=funit, logfile=logfile)
    else:
        return nvdla.convBias(ftens, ktens, bias, stride=stride, padding=padding, dilation=dilation, logfile=logfile)


##############################

def testroutine(nvdla, dbgcfg, layerid, dutlayer, dbglayer, testnum,
                ftile, funit, fstart, fstop, fnumber, seu=False, verbose=False):

    with open(dbgcfg, 'r') as fd:
        cfgdict = yaml.load(fd, Loader=yaml.SafeLoader)
        maxOutSize = cfgdict['host-system']['outmem-size']

    assert testnum > 0, "Test number cannot be <= 0"

    error_rate = np.zeros((testnum,))
    error_diffs = np.zeros((testnum,))

    for testit in range(testnum):

        # input_gen_exit = False
        # while(not input_gen_exit):
        #     stride   = ((randval(MAXSTRIDE-1)   +1), (randval(MAXSTRIDE-1)   +1))
        #     padding  = ((randval(MAXPADDING)),       (randval(MAXPADDING))      )
        #     dilation = ((randval(MAXDILATION-1) +1), (randval(MAXDILATION-1) +1))

        #     B = randval(MAXBATCH-1) +1
        #     K = randval(MAXCHANNELS-1) +1
        #     C = (randval(MAXCHANNELS-1) +1) if (layerid != 'relu') else (K)
        #     R = randval(MAXWHEIGHT-1) +1
        #     S = randval(MAXWWIDTH-1) +1

        #     R_ = (R-1)*dilation[0] +1
        #     S_ = (S-1)*dilation[1] +1

        #     H_ = randval(MAXHEIGHT) +1
        #     W_ = randval(MAXWIDTH) +1

        #     H = (H_-1)*stride[0] -2*padding[0] +R_
        #     W = (W_-1)*stride[1] -2*padding[1] +S_

        #     if((H_>0) and (W_>0) and (H>0) and (W>0) and (R_>0) and (S_>0) and ((B*K*H_*W_)<maxOutSize)):
        #         input_gen_exit = True

        # Benchmark 1
        K = 512
        R = 3
        S = 3

        B = 1
        C = 256
        H = 28
        W = 28

        stride = (1,1)
        padding = (1,1)
        dilation=(1,1)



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
        print(f'-I: Stride               {stride}')
        print(f'-I: Padding              {padding}')
        print(f'-I: Dilation             {dilation}')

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
            elapsed_time = (stop-start).total_seconds()*1000

            if((golden.shape == dut.shape) and np.allclose(golden, dut, rtol=args.threshold)):
                print(f'-I: {layerid} 4D test {testit} PASSED (elapsed: {(stop-start).total_seconds()*1000} ms)')
                if layerid == "relu":
                    csv_path = "ET_relu.csv"
                elif layerid == "conv":
                    csv_path = "ET_conv.csv"
                else:
                    csv_path = f"ET_{args.model}_convBias.csv"

                    # append row: testit elapsed_time
                with open(csv_path, "a", encoding="utf-8", newline="") as f:
                        writer = csv.writer(f)   # default delimiter = comma
                        writer.writerow([testit, elapsed_time])
                  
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
                                print(golden)
                                print('--------------------------------------------------')
                                print('DUT')
                                print(dut)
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
            dut    = dutlayer(nvdla, Fmap, Kmap, Bias, stride, padding, dilation, funit, seu, ftile, fstart, fstop, fnumber, logfile=f'seu_{layerid}{testit}.csv')
            stop   = datetime.now()
            elapsed_time = (stop-start).total_seconds()*1000

            # if(dut[0].shape != golden.shape):
            #     print(f'-E: Expected tensors of shape {golden.shape}, but received of shape {dut[0].shape}')
            #     print(f'-E: {layerid} 4D test {testit} FAILED')
            #     sys.exit('-E: DEBUG  FAILED')
            
            # if(fnumber > 0 and dut.shape[0] != fnumber):
            #     print(f'-E: Expected tensors with {fnumber} outputs, but received of {dut.shape[0]} outputs')
            #     print(f'-E: {layerid} 4D test {testit} FAILED')
            #     sys.exit('-E: DEBUG  FAILED')

            # print(f'Output has shape: {dut.shape}')

            # dut = filterArray(dut, golden)
            # errors = dut.shape[0]
            # print(f'-I(test {testit}): injected {errors} errors over {args.fnumber} runs')

            if(fnumber == 0):
                if((golden.shape == dut.shape) and np.allclose(golden, dut, rtol=args.threshold)):
                    print(f'-I: {layerid} 4D test {testit} PASSED (elapsed: {(stop-start).total_seconds()*1000} ms)')
                    if layerid == "relu":
                        csv_path = "ET_relu.csv"
                    elif layerid == "conv":
                        csv_path = "ET_conv.csv"
                    else:
                        csv_path = f"ET_{args.model}_convBias.csv"

                    # append row: testit elapsed_time
                    with open(csv_path, "a", encoding="utf-8", newline="") as f:
                        writer = csv.writer(f)   # default delimiter = comma
                        writer.writerow([testit, elapsed_time])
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
                                    print(golden)
                                    print('--------------------------------------------------')
                                    print('DUT')
                                    print(dut)
                                    print('--------------------------------------------------')
                                    print(f'Features Tensor Parameters: {Fmap.shape}')
                                    print(f'Weights Tensor Parameters:  {Kmap.shape}')
                                    print(f'Golden Tensor Parameters:   {golden.shape}')
                                    print(f'DUT Tensor Parameters:      {dut.shape}')
                                    print('--------------------------------------------------')
                                    print(f'-E: {layerid} 4D test {testit} FAILED')
                                    sys.exit('-E: DEBUG  FAILED')

                print(f'Output has shape: {dut.shape}')

            else:
                if((golden.shape == dut.shape) and np.allclose(golden, dut, rtol=args.threshold)):
                    print(f'-I: {layerid} 4D test {testit} PASSED (elapsed: {(stop-start).total_seconds()*1000} ms)')
                    if layerid == "relu":
                        csv_path = "ET_relu.csv"
                    elif layerid == "conv":
                        csv_path = "ET_conv.csv"
                    else:
                        csv_path = f"ET_{args.model}_convBias.csv"

                    # append row: testit elapsed_time
                    with open(csv_path, "a", encoding="utf-8", newline="") as f:
                        writer = csv.writer(f)   # default delimiter = comma
                        writer.writerow([testit, elapsed_time])
                    if verbose:
                        print('-I: output tensor is:')
                        print(dut)

                else:
                    if(golden.shape != dut.shape):
                        print(f'-E: Expected tensor of shape {golden.shape}, but received of shape {dut.shape}')
                        sys.exit('-E: DEBUG  FAILED')

                    diff = golden - dut
                    diff_nonzero = np.count_nonzero(diff)
                    error_rate[testit] = int(diff_nonzero > 0)
                    error_diffs[testit] = diff_nonzero

                    print(f'-I: {layerid} 4D test {testit} PERFORMED (elapsed: {elapsed_time} ms, diff: {diff_nonzero})')

                    if layerid == "relu":
                        csv_path = "ET_relu.csv"
                    elif layerid == "conv":
                        csv_path = "ET_conv.csv"
                    else:
                        csv_path = f"ET_{args.model}_convBias.csv"

                    with open(csv_path, "a", encoding="utf-8", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([testit, elapsed_time])

                    if verbose:
                        print('-I: output tensor is:')
                        print(dut)        
                # else:
                #     if(golden.shape != dut.shape):
                #         print(f'-E: Expected tensor of shape {golden.shape}, but received of shape {dut.shape}')
                #     else:
                #         print(f'-I: dut {layerid} seu')
                #         start  = datetime.now()
                #         dut    = dutlayer(nvdla, Fmap, Kmap, Bias, stride, padding, dilation,
                #                         funit, seu, ftile, fstart, fstop, fnumber,
                #                         logfile=f'seu_{layerid}{testit}.csv')
                #         stop   = datetime.now()
                #         elapsed_time = (stop - start).total_seconds() * 1000

                #         print(f'Output has shape: {dut.shape}')

                #         diff = golden - dut
                #         diff_nonzero = np.count_nonzero(diff)
                #         print(f'    Difference:  {diff_nonzero}')

                #         error_rate[testit] = int(diff_nonzero > 0)
                #         error_diffs[testit] = diff_nonzero
               

                # print(f'Output has shape: {dut.shape}')

                
            diff = golden - dut
            diff_nonzero = np.count_nonzero(diff)
            print(f'    Difference:  {diff_nonzero}')

            error_rate[testit] = int(diff_nonzero > 0)
            error_diffs[testit] = diff_nonzero

            if (fnumber == 0) and (diff_nonzero > 0):
                print(f"Output Tensor has {diff_nonzero} different elements with fnumber == 0")
                sys.exit('-E: DEBUG  FAILED')
    
    if not seu:
        print('ALL TESTS PASSED')
    else:
        print('ALL TESTS PERFORMED')

        error_rate_v = pd.Series(error_rate).sum() / testnum
        error_diffs = pd.Series(error_diffs)
        error_diffs = error_diffs[error_diffs != 0]
        avg_diffs = error_diffs.mean()

        print(f"Error Rate: {error_rate_v}")
        print(f"Average Diff Values: {avg_diffs}")
        print(f"Min:         {error_diffs.min()}")
        print(f"Max:         {error_diffs.max()}")
        print(f"Mean:        {error_diffs.mean()}")
        print(f"Median:      {error_diffs.median()}")
        print(f"Q25:         {error_diffs.quantile(0.25)}")
        print(f"Q75:         {error_diffs.quantile(0.75)}")

        # ── Confidence intervals for the Error Rate (Bernoulli) ────────────
        print(f"\n--- Confidence Intervals for Error Rate (95%) ---")
        z = 1.96   # 95% confidence level

        n   = testnum
        p   = pd.Series(error_rate).sum() / n
        k   = int(p * n)   # number of corrupted runs
    
            # 1. Wald interval (normal approximation)
        wald_margin = z * np.sqrt((p * (1 - p)) / n)
        print(f"Wald:            [{p - wald_margin:.4f}, {p + wald_margin:.4f}]")
    
            # 2. Wilson interval (more accurate near 0 and 1)
        wilson_center = (p + z**2 / (2*n)) / (1 + z**2 / n)
        wilson_margin = (z * np.sqrt(p*(1-p)/n + z**2/(4*n**2))) / (1 + z**2/n)
        print(f"Wilson:          [{wilson_center - wilson_margin:.4f}, {wilson_center + wilson_margin:.4f}]")
    
            # 3. Clopper-Pearson exact interval (most conservative, gold standard)
        cp_lo = stats.beta.ppf(0.025, k,     n - k + 1) if k > 0     else 0.0
        cp_hi = stats.beta.ppf(0.975, k + 1, n - k)     if k < n     else 1.0
        print(f"Clopper-Pearson: [{cp_lo:.4f}, {cp_hi:.4f}]")    

##############################

parser = argparse.ArgumentParser()

parser.add_argument('--layer', type=str, default='conv', choices=layers, help='Tested Layer')
parser.add_argument('--testnum', type=int, default=1, help='Set number of tests')
parser.add_argument('--threshold', type=float, default=1e-1, help='Set maximum error tolerance in output check')
parser.add_argument('--verbose', action='store_true', help='Verbose Testing')
parser.add_argument('--config', help='Config identifier file')
parser.add_argument('--profiler', action='store_true', help='Test profilation options')
parser.add_argument('--saf', action='store_true', help='Test stuck-at fault options')
parser.add_argument('--seu', action='store_true', help='Test single-event upset options')
parser.add_argument('--fnumber', type=int, default=0, help='Number of injected fault')
parser.add_argument('--funit', type=str, default='top', choices=units, help='Injected fault unit')
parser.add_argument('--fstart', type=int, default=0, help='Start of injection window')
parser.add_argument('--fstop', type=int, default=0, help='End of injection window')
parser.add_argument('--fctile', type=int, default=0, help='Injected C Tile')
parser.add_argument('--fbtile', type=int, default=0, help='Injected B Tile')
parser.add_argument('--fktile', type=int, default=0, help='Injected K Tile')
parser.add_argument('--model', required=True, choices=['alexnet', 'resnet9', 'vgg11'])


args = parser.parse_args()

# FIXME
if(args.saf):
    raise ValueError('SAF Currently not supported')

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

nvdla.core.clear_faults()

if args.saf:
    sa0num = 0
    sa1num = 0
    for i in range(args.fnumber):
        if randint(0, 1) == 0:
            sa0num += 1
        else:
            sa1num += 1
    nvdla.core.inject(fault_loc=args.funit, fault_model='sa0', fault_number=sa0num)
    nvdla.core.inject(fault_loc=args.funit, fault_model='sa1', fault_number=sa1num)

##############################

if args.layer == 'relu':
    testroutine(nvdla, dbgcfg, args.layer, dutRelu, relu, args.testnum, (args.fbtile,args.fctile,args.fktile), args.funit, args.fstart, args.fstop, args.fnumber, args.seu, args.verbose)

elif args.layer == 'conv':
    testroutine(nvdla, dbgcfg, args.layer, dutConv, conv, args.testnum, (args.fbtile,args.fctile,args.fktile), args.funit, args.fstart, args.fstop, args.fnumber, args.seu, args.verbose)

elif args.layer == 'convbias':
    testroutine(nvdla, dbgcfg, args.layer, dutConvBias, convBias, args.testnum, (args.fbtile,args.fctile, args.fktile), args.funit, args.fstart, args.fstop, args.fnumber, args.seu, args.verbose)
else:
    print(f'Unsupported Layer: {args.layer}')
    sys.exit(2)

##############################

print('-I: ALL TESTS PASSED')
