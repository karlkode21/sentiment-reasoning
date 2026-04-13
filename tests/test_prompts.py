from outperform.utils.prompts import format_teacher, format_student, format_judge


def test_teacher_prompt_includes_entities_and_statement():
    out = format_teacher(
        statement="patient has fever",
        entities=[{"mention": "fever", "semantic_type": "Sign or Symptom"}],
    )
    assert "patient has fever" in out
    assert "fever" in out
    assert "Sign or Symptom" in out
    assert "JSON" in out


def test_student_plain_does_not_include_entities():
    out = format_student(statement="foo", entities=None, cegr=False)
    assert "foo" in out
    assert "Clinical entities" not in out


def test_student_cegr_includes_entity_list():
    out = format_student(
        statement="foo",
        entities=[{"mention": "fever", "semantic_type": "Sign or Symptom"}],
        cegr=True,
    )
    assert "Clinical entities" in out
    assert "fever" in out


def test_judge_prompt_has_three_dimensions():
    out = format_judge(statement="s", label="POSITIVE", rationale="r")
    assert "transcript_faithfulness" in out
    assert "label_support" in out
    assert "clinical_plausibility" in out
