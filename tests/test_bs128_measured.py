"""Synthetic raw producer shapes. No SRT, Docker, judge installation or GPU required."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/p) for p in ('eval','gpu_unit','pkg')]
import bs128_evidence as ev
from bs128_frozen import native_dp, native_layout, launch
from bs128_fa3 import decode_orders, series, layout
from bs128_timing import price_layout


def replica_trace(dp=2, drain=False):
    orders = [list(range(i,128,dp))[::-1] for i in range(dp)]
    width = 16//dp
    record = dict(replicas=[], events=[], effects=[], scheduler_sha256='s', prompts_sha256='p',
                  topology=[2,16,16,dp], attention_mesh=[[r%width,width,r//width,dp] for r in range(16)],
                  device=dict(ranks=['a'*64]*16, requests=['b'*64]*128, orders=orders))
    for owner,order in enumerate(orders):
        plans = [dict(mode='extend',rows=[[r,0,64] for r in order])]
        if owner:
            plans[0]['rows'][0][1] = 32
            plans.insert(0,dict(mode='extend',rows=[[order[0],0,32]]))
        plans.extend(dict(mode='decode',rows=[[r,64+j,65+j] for r in order]) for j in range(127))
        serial = owner == 1 and drain
        effects = []
        for i in range(len(plans)):
            effects.extend([[k,i] for k in ('poll','ready','launch','war')])
            if not serial and i:
                effects.append(['wait',i-1])
            effects.append(['sample',i])
            if serial:
                effects.append(['wait',i])
        if not serial:
            effects.append(['wait',len(plans)-1])
        record['events'].append([e for e in effects if e[0] not in ('war','sample')])
        record['effects'].append(effects)
        record['replicas'].append(plans)
    return record


def host(dp=2):
    return dict(dp=dp,interval=16,ranks=[[[[1.,1.+(i==15)]]*32 for _ in range(7)] for i in range(16)])


def network():
    ranks = []
    for i in range(16):
        half = 8*(i//8)
        rows = [dict(op=op,members=list(group),nbytes=512,dtype='bfloat16',rank=i,launches=1,
                     median_us=t,samples_us=[t]*9) for op,group,t in (
                         ('all_gather',range(half,half+8),1.),('reduce_scatter',range(16),2.))]
        ranks.append(rows)
    return dict(dp=2,device='test',torch='original',nccl=[2,20,0],ranks=ranks)


class Measured(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self,name,data):
        path = self.root/name
        path.write_text(json.dumps(data))
        return ev.pin(path)

    def test_independent_native_admission(self):
        manifest = dict(server_args=['--disable-cuda-graph','--attn-dp-size=2'],environment={})
        self.write('switches.json',manifest)
        self.assertEqual(native_dp(self.root),2)
        with self.assertRaises(ValueError):
            launch(self.root)
        for args,tp in ((['--schedule-policy','lpm','--ep','8'],16),
                        (['--tp-size','8','--ep-size','8','--pp-size','2'],8)):
            self.write('switches.json',dict(manifest,server_args=args))
            actual = native_layout(self.root)
            self.assertEqual((actual['tp_size'],actual['ep_size']),(tp,8))
        for change in (dict(server_args=['--model-path=/wrong']),dict(environment=dict(PYTHONPATH='/wrong')),
                       dict(server_args=['--dp-size','2']),dict(server_args=['--tp-size','8'])):
            self.write('switches.json',dict(manifest,**change))
            with self.assertRaises(ValueError):
                native_dp(self.root)

    def test_same_math_uneven_prefill_parallel_and_serial_waits(self):
        for dp,drain,us in ((1,False,12.),(2,False,8.),(2,True,11.)):
            trace = replica_trace(dp,drain)
            device = deepcopy(trace['device'])
            timeline = dict(steps_us=[12. if dp==1 else 8.]*127,rank_kernel_work_us=[6.]*16,
                            collectives_per_rank=[dict(all_reduce=1,all_gather=1,reduce_scatter=1)]*16)
            ref = dict(device=device,timeline=timeline)
            options = dict(dp=dp,interval=16)
            trace.update(valid=True,timeline=dict(steps_us=[.01]*127))
            price = price_layout(trace,ref,[64]*128,host(dp),options)
            self.assertEqual(price['covered_steady_step_us'],us)
            self.assertNotIn('valid',price)
            trace['device']['ranks'][8]='changed'
            with self.assertRaises(ValueError):
                price_layout(trace,ref,[64]*128,host(dp),options)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'timeline needs numpy')
    def test_rank_arrival_can_switch_each_step(self):
        from decode_timeline import native_network_lookup, replay_profile
        net = network()
        traces = []
        for rank,rows in enumerate(net['ranks']):
            calls = [('attention_geometry',0,()), ('stream_switch',0,1),('work',rank,()),
                     ('stream_switch',1,0),('stream_wait',0,1)]
            calls.extend((r['op'],tuple(r['members']),(r['nbytes'],r['dtype'])) for r in rows)
            traces.append(calls)
        def price():
            return replay_profile(traces,network=native_network_lookup(net,launches=1),
                                  kernel=lambda *a: ('work',4.),attention_us=[[2.,7.]]*8+[[6.,1.]]*8)
        self.assertEqual(price()['steps_us'],[9.,10.])
        net['ranks'][8].pop()
        with self.assertRaises(ValueError):
            price()

    def test_every_replica_order_step_and_probe(self):
        trace = replica_trace()
        orders = decode_orders(trace,[64]*128)
        entries = []
        for owner in range(2):
            for i in range(1,128):
                entries.append(dict(rows=64,q_heads=4,kv_heads=1,page_size=64,decode_steps=i,
                                    sequence_lengths=[64+i]*64,max_length=64+i,
                                    page_geometry=[64,64*((127+i)//64),64],
                                    median_us=owner+1,samples_us=[owner+1]*11))
        g = dict(layout=layout(2),orders=deepcopy(orders),capability=[9,0],prompts_sha256='p',
                 probe_sha256='probe',entries=entries)
        page = SimpleNamespace(allocated_pages=lambda l,p,i:i,
                               page_geometry=lambda i,l,p:(64,64*((127+i)//64),64))
        def lookup():
            return series(g,'p',[64]*128,[[64,128,64]]*2,'probe',orders)
        with patch.dict(sys.modules,decode_page_table=page):
            self.assertEqual(lookup(),[[1]*127,[2]*127])
            g['orders'][1].reverse()
            with self.assertRaises(ValueError):
                lookup()
            g['orders'][1].reverse()
            g['entries'][210]['sequence_lengths'][0] += 1
            with self.assertRaises(ValueError):
                lookup()
        trace['replicas'][1][-1]['rows'].reverse()
        with self.assertRaises(ValueError):
            decode_orders(trace,[64]*128)

    def test_operator_provenance_and_raw_pins(self):
        entry = dict(host=self.write('host',host()),network=self.write('net',network()))
        origin = dict(source='fixture',geometry=[2,8,16,2,128,16],inside_graph=False,
                      host_sha256=entry['host']['sha256'],network_sha256=entry['network']['sha256'])
        entry['origin'] = self.write('origin',origin)
        orders = replica_trace()['device']['orders']
        grid = self.write('grid',dict(device='test',layout=layout(2),orders=orders,prompts_sha256='p',
                                      image=ev.IMAGE_ID,seed_sha256='seed'))
        key,split = ev.validate_timing(entry,grid,'seed')
        cfg = dict(seed_sha256='seed',timing_profiles={key:entry},grids={split:grid},primitive_sha256='raw')
        ident = dict(prompts_sha256='p',workload_sha256='w')
        def load():
            return ev.resolve_timing(cfg,ident,dict(dp=2,interval=16),orders)
        with patch.object(ev,'primitive_root',return_value='raw'):
            self.assertEqual(load()['host_profile'],entry['host']['path'])
        self.write('net',dict(network(),torch='changed'))
        with self.assertRaisesRegex(ValueError,'pin'):
            load()

    def test_worker_retries_same_layout_without_scoring_from_time(self):
        import bs128_cpu_worker as worker
        from bs128_frozen import SCHEDULER, materialize_prompts
        from hashlib import sha256
        tree = self.root/'tree'
        (tree/SCHEDULER).parent.mkdir(parents=True)
        (tree/SCHEDULER).write_text('')
        self.write('tree/switches.json',dict(environment={},server_args=['--attn-dp-size','2','--enable-dp-lm-head',
                                                                       '--scheduler-recv-interval','16']))
        model = self.write('model',dict(architectures=['Qwen3_5MoeForConditionalGeneration'],text_config=dict(
            num_hidden_layers=60,num_experts=512,hidden_size=4096,num_experts_per_tok=10)))['path']
        data = b'{"prompt_length":64}'
        cfg = dict(workloads=[sha256(data).hexdigest()],measured_objective=True,seed=tree,
                   seed_sha256=worker.tree_digest(tree),judge=model,model_config=model,
                   host_profile=self.write('host',host())['path'])
        trace = replica_trace()
        trace.update(prompts_sha256=sha256(materialize_prompts(data)).hexdigest(),
                     scheduler_sha256=sha256(b'').hexdigest(),executed={})
        for plans in trace['replicas']:
            for plan in plans:
                plan['sampled'] = [9]*len(plan['rows'])
                plan['committed'] = [[9] if e>=64 else [] for _,_,e in plan['rows']]
        def replay(*args,**kwargs):
            us = 8. if kwargs.get('trusted') else .01
            return dict(trace,timeline=dict(steps_us=[us]*127,rank_kernel_work_us=[6.]*16,
                        collectives_per_rank=[dict(all_gather=1,reduce_scatter=1)]*16))
        side = self.root/'trace.json'
        with (patch.object(worker,'native_image',return_value=ev.IMAGE_ID),
              patch.object(worker,'replay',replay),patch.object(worker,'calibration_identity',return_value='price'),
              patch.object(worker,'resolve_timing',return_value=cfg)):
            with self.assertRaisesRegex(worker.Unsupported,'TTFT'):
                worker.check(tree,data,cfg,trace_path=side)
            self.assertEqual(json.loads(side.read_bytes())['profile']['covered_steady_step_us'],8.)
            with patch.object(worker,'consume',return_value=(None,dict(native_quality_measured=1))):
                self.assertEqual(worker.check(tree,data,cfg)['elapsed_ms'],.008)
            with patch.object(worker,'consume',return_value=('incorrect_output',dict(native_quality_measured=1))):
                result = worker.check(tree,data,cfg)
                self.assertFalse(result['valid'])
                self.assertIsNone(result['elapsed_ms'])

    def test_quality_requires_exact_decisions_and_recomputes_gates(self):
        trace = replica_trace()
        ident = dict(image=ev.IMAGE_ID,prompts_sha256='p',scheduler_sha256='s',tree_sha256='x',dp=2)
        bound = ev.binding(ident,trace,'a'*64)
        meta = dict(n_req=128,n_tok=128,matched_count=128,all_match=True,errors=[])
        metrics = dict(status='OK',ttft_ratio=1.,forcing=dict(meta=meta,kl_mean_ratio=1.,kl_p99_ratio=1.,
            kl=dict(positions=16384,missing=[])),samples_gate3=dict(meta=meta,agreement=dict(tokens=16384,
            missing=[],agree_abs_mean=.01,agree_abs_p99=.02,inside_ref_top20=1.)))
        def cfg():
            cap = dict(binding=bound,metrics=metrics,native_ranks=['c'*64]*16,report_sha256='d'*64)
            return dict(quality_profiles={ev.digest(bound):self.write('quality',cap)},checkpoint_sha256='a'*64)
        self.assertIsNone(ev.consume(cfg(),ident,trace)[0])
        metrics['ttft_ratio']=1.16
        self.assertEqual(ev.consume(cfg(),ident,trace)[0],'latency_limit')
        metrics['forcing']['kl_mean_ratio']=1.81
        self.assertEqual(ev.consume(cfg(),ident,trace)[0],'incorrect_output')
        for change in (dict(ident,tree_sha256='other'),dict(ident,workload_sha256='other')):
            with self.assertRaises(KeyError):
                ev.consume(cfg(),change,trace)
        trace['device']['requests'][17] = '0'*64
        with self.assertRaises(KeyError):
            ev.consume(cfg(),ident,trace)
        trace['device']['requests'][17] = 'b'*64
        trace['replicas'][1][0]['rows'][0][2] -= 1
        with self.assertRaises(KeyError):
            ev.consume(cfg(),ident,trace)
