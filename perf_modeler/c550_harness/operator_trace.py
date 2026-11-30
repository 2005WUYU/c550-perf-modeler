"""Associate asynchronous Kineto activities with CPU record_function invocations."""
from collections import defaultdict


def extract_invocations(trace_events, markers, *, include_cpu_stack=False):
    names = set(markers)
    spans = {(e['pid'], e['tid'], e['name']): (e['ts'], e['ts'] + e['dur'])
             for e in trace_events if e.get('cat') == 'user_annotation' and e.get('name') in names}

    def owner(e):
        start, end = e['ts'], e['ts'] + e.get('dur', 0)
        return next((mark for (pid, tid, mark), (left, right) in spans.items()
                     if pid == e['pid'] and tid == e['tid'] and left <= start and end <= right), None)

    by_launch = {}
    by_external_id = {}
    for event in trace_events:
        category = event.get('cat')
        if category in {'cuda_runtime', 'cpu_op', 'user_annotation'} and event.get('ph') == 'X':
            mark = owner(event)
            if mark is None:
                continue
            args = event.get('args', {})
            if args.get('External id') is not None:
                by_external_id[args['External id']] = mark
            if category == 'cuda_runtime' and args.get('correlation') is not None:
                by_launch[args['correlation']] = (mark, event['name'])
    stacks = {}
    if include_cpu_stack:
        cpu_spans = defaultdict(list)
        for event in trace_events:
            if event.get('cat') == 'cpu_op' and event.get('ph') == 'X':
                cpu_spans[event['pid'], event['tid']].append(event)
        for event in trace_events:
            correlation = event.get('args', {}).get('correlation')
            if event.get('cat') != 'cuda_runtime' or correlation not in by_launch:
                continue
            start, end = event['ts'], event['ts'] + event.get('dur', 0)
            parents = [op for op in cpu_spans[event['pid'], event['tid']]
                       if op['ts'] <= start and end <= op['ts'] + op['dur']]
            stacks[correlation] = [op['name'] for op in sorted(parents, key=lambda op: -op['dur'])]
    owned = defaultdict(list)
    for event in trace_events:
        if event.get('cat') not in {'kernel', 'gpu_memcpy', 'gpu_memset'}:
            continue
        args = event.get('args', {})
        mark, api = by_launch.get(args.get('correlation'), (None, None))
        if mark is None:
            mark = by_external_id.get(args.get('External id'))
        if mark is not None:
            owned[mark].append(dict(name=event['name'], start_us=event['ts'],
                                    duration_us=event['dur'], stream=args.get('stream'),
                                    details=dict(args, kind=event['cat'], runtime=api,
                                                 timestamp_us=event['ts'])))
            if include_cpu_stack:
                owned[mark][-1]['details']['cpu_operator_stack'] = stacks.get(args.get('correlation'), [])
    result = {}
    for mark in markers:
        events = sorted(owned[mark], key=lambda e: e['start_us'])
        if events:
            origin = events[0]['start_us']
            for event in events:
                event['start_us'] -= origin
        result[mark] = events
    return result
