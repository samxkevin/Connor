from pathlib import Path
from app.rag.service import default_policy_directory
from tests.evaluation.evaluate_rag import evaluate

def test_default_policy_path_is_repo_anchored_and_has_six_synthetic_documents():
    directory=default_policy_directory()
    assert directory.is_absolute()
    assert directory == Path(__file__).resolve().parents[2] / 'data' / 'policies'
    assert len(list(directory.glob('*.md'))) == 6

def test_offline_retrieval_evaluation_is_reproducible_and_explicitly_qualified():
    result=evaluate()
    assert result['dataset_cases']==12
    assert result['answerable_cases']==9 and result['unsupported_cases']==3
    assert result['recall_at_3']==1.0
    assert result['mrr_expected_section']==0.9259
    assert result['source_and_section_hit_at_3']==1.0
    assert result['unsupported_query_with_any_policy_term_overlap_rate']==0.3333
    assert 'not production-vector retrieval' in result['caveat']
