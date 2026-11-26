from eval.run_eval import cites_expected, keyword_recall, load_questions, retrieval_metrics


def test_question_set_is_well_formed(settings):
    questions = load_questions()
    assert len(questions) == 30
    for q in questions:
        assert (settings.raw_dir / q["expected_file"]).exists(), q["id"]
        assert q["keywords"]


def test_keyword_recall():
    assert keyword_recall("Reset OneDrive and turn off Files On-Demand", ["files on-demand", "reset"]) == 1.0
    assert keyword_recall("nothing here", ["a b", "reset"]) == 0.0


def test_cites_expected(bot):
    hits = bot.retrieve("OneDrive error 0x8007016a cloud file provider", k=3)
    assert cites_expected("Do X [1].", hits, hits[0][0].file)
    assert not cites_expected("No citation.", hits, hits[0][0].file)


def test_retrieval_metrics_range(bot):
    metrics = retrieval_metrics(bot, load_questions(limit=5))
    assert 0 <= metrics["hit@1"] <= metrics["hit@3"] <= metrics["hit@5"] <= 1
