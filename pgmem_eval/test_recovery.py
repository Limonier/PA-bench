"""Offline checks of DNS fallback, worker isolation and absolute-path scoring."""
import pathlib,tempfile
from unittest.mock import patch
import llm,build,score,runtime_io

def main():
    import model_transport as net,os,json
    class Response:
        def __iter__(self):
            return iter([b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1}}\n',b'data: [DONE]\n'])
    metrics={}
    result=net.stream(Response(),object(),metrics,net.time.monotonic())
    assert result['choices'][0]['message']['content']=='OK' and 'first_answer_seconds' in metrics
    with patch.dict(os.environ,PGMEM_EVAL_BUILDER_KEY='offline-test-key'):
        chat=llm.ChatClient('builder')
    with patch.object(net,'request',side_effect=[OSError('temporary')]*6+[{'choices':[]}]),patch.object(net,'permit'),patch.object(net,'circuit'),patch.object(net,'backoff',return_value=0),patch.object(net,'alert') as alert,patch.object(llm.time,'sleep'):
        chat._post({},1)
        assert alert.call_count==1 and alert.call_args.args[1]==6
    net.FAILURES=3;net.UNTIL=0;net.PROBE=False
    net.permit();assert net.PROBE
    net.circuit(True);assert net.FAILURES==0 and not net.PROBE
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);runtime_io.write_json(p/'row.json',{'x':1})
        (p/'data.jsonl').write_text('{"x":1}\n')
        assert score.read_jsonl(str(p/'*.jsonl'))==[{'x':1}]
        client=llm.CachingClient(llm.StubClient(),p/'cache.jsonl')
        with patch.object(client.client,'generate',side_effect=[llm.NetworkError('temporary'),{'answer':'ok'}]) as api,patch.object(llm.time,'sleep'):
            assert client.generate('same pending request')['answer']=='ok'
            assert api.call_count==2 and api.call_args_list[0]==api.call_args_list[1]
        client.local.failure=RuntimeError('previous graph')
        instance=type('I',(),{'pairs':lambda s:iter([]),'n_pairs':lambda s:0})()
        graph=type('G',(),{'finalize_chunk':lambda s,**k:None,'get_node_counts':lambda s:{},'get_memory_stats':lambda s:{}})()
        with patch.object(build,'new_module',return_value=graph):
            result=build.build_instance(instance,client,p/'build',None,None,save_snapshot=False)
        assert result['status']=='built' and client.local.failure is None
    print('Recovery checks passed')

if __name__=='__main__':main()
