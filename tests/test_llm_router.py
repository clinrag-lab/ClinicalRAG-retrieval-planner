import pytest
from clinrag.baselines.llm_router import LLMRouter, parse_sources
from clinrag.question import QuestionSpec, StructuredFilter

@pytest.mark.parametrize('raw,expected', [('{"sources":["notes"]}', {'notes'}), ('{"sources":["graph","notes"]}', {'graph','relational','notes'})])
def test_parse(raw, expected):
    assert parse_sources(raw) == expected

@pytest.mark.parametrize('raw', ['oops', '{"sources":[]}', '{"sources":["unknown"]}', '{"sources":[{}]}'])
def test_invalid(raw):
    with pytest.raises(ValueError):
        parse_sources(raw)

def test_decide():
    q = QuestionSpec(qid='x', text='Which admissions with creatinine above 2 mention dialysis?', qclass='C', relational_filter=StructuredFilter(50912, '>', 2), note_query='dialysis', required_sources=frozenset({'relational','notes'}))
    def generate(messages):
        assert messages[-1]['content'] == q.text
        return '{"sources":["relational","notes"]}', 30, 9
    r = LLMRouter(generate)
    d = r.decide(q)
    assert d.plan.note_search.mode == 'filter_first'
    assert d.predicted_sources == {'relational','notes'}
    assert r.last_prompt_tokens == 30
    assert d.planning_overhead_ms >= 0
    r.generate = lambda _: ('bad', 30, 1)
    assert r.decide(q).plan.name == 'query_all'
    assert r.last_parse_failed
