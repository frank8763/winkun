"""Cross-check both old forecasts and seal the new archive views before labels."""
from t1200s_io import *
def run():
    out=start('CHECK')
    assert not (out/'INDEPENDENT_START.json').exists()
    pins={rel(F/'CHECK.json'):sha(F/'CHECK.json')};docs=[];views=[]
    for role in ['COLD5','MAIN5']:
        path=out/(role+'.json');d=load(path);assert not d['labels_read']
        pins.update(d['snapshot']);pins[rel(path)]=sha(path)
        docs.append(load(F/(role+'.json')));views.append(d)
        assert d['new_projections']==d['new_forecasts']==d['new_bounds']==0
    verify(pins);reg=load(out/'REGISTRATION.json')
    assert views[0]['wall_ns']<load(out/'MAIN5_START.json')['wall_ns']
    split=partition({n:dict(input=[v['history']]) for n,v in views[0]['rows'].items()})
    assert all(split[k]==reg['source'][k] for k in split)
    fields=['arms','fields','order','channels','columns']
    stats=compare([docs[0][k] for k in fields],[docs[1][k] for k in fields])
    viewstat=compare(views[0]['rows'],views[1]['rows'])
    blocks=load(F/'CHECK.json')['blocks']
    assert len(blocks)==143 and sorted(n for v in blocks.values() for n in v)==docs[0]['order']
    finish(out,'CHECK','ARCHIVE_INPUTS_SEALED',snapshot=pins,labels_read=False,comparison=stats,
        views=viewstat,blocks=blocks,original_admissible=False,forecasts_created=0)
if __name__=='__main__':run()
