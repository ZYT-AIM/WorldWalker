import json


def attach_targets(plan):
    additions = {}
    plan['visual_targets'] = []
    for m in plan['messages']:
        for block in m['blocks']:
            if block.get('name') != 'vln_move':
                continue
            args = json.loads(block['text'])
            kind = 'point' if args.get('point') is not None else 'bbox' if args.get('bbox') is not None else None
            if kind is None:
                continue
            result = next((r for r in plan['messages'] if r.get('tool_call_id') == block.get('id')
                           and r['role'] == 'toolResult' and block.get('id')), None)
            if result is None:
                continue
            start, end = m['end_frame'], result['frame']
            source = plan['poses'][plan['frames'][start]]
            target = dict(kind=kind, coords=args[kind], source_pose=dict(source),
                          id=block['id'], frame=start, end_frame=end)
            plan['visual_targets'].append(target)
            for frame in range(start, end):
                original = plan['frames'][frame]
                key = (original, target['id'])
                if key not in additions:
                    additions[key] = len(plan['poses'])
                    plan['poses'].append(dict(plan['poses'][original], visual_target=target))
                plan['frames'][frame] = additions[key]
