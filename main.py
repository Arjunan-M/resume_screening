import httpx
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

API_BASE_URL = "http://127.0.0.1:8000"
MODEL_NAMES = ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]


def _candidate_from_api(item):
	return {
		"rank": item["rank"],
		"filename": item["filename"],
		"json_path": item["json_path"],
		"resume_id": item["resume_id"],
		"candidate_id": item["candidate_id"],
		"candidate_code": item["candidate_code"],
		"extracted_text": item["extracted_text"],
		"chunks": item["chunks"],
		"embeddings": np.asarray(item["embeddings"]),
		"ranked_chunks": [
			(chunk["chunk_index"], chunk["similarity"])
			for chunk in item["ranked_chunks"]
		],
		"resume_score": item["score"],
		"similarity_score": item["similarity_score"],
		"score_basis": item["score_basis"],
		"evaluation": item["evaluation"],
		"matched_chunks": item["matched_chunks"],
	}


st.set_page_config(page_title="Resume Screening", layout="wide")
st.title("Resume Screening")


with st.form("resume_upload"):
	uploaded_files = st.file_uploader(
		"Resume files",
		type=["pdf", "docx"],
		accept_multiple_files=True,
	)
	job_description = st.text_area(
		"Job description",
		placeholder="Paste the job description here...",
		height=200,
	)
	top_n = st.number_input(
		"Number of top candidates to show",
		min_value=1,
		max_value=50,
		value=5,
		step=1,
	)
	model_name = st.selectbox("Embedding model", MODEL_NAMES)
	similarity_threshold = st.slider(
		"Chunk similarity threshold",
		min_value=0.30,
		max_value=0.90,
		value=0.55,
		step=0.05,
		help="A sentence below this cosine similarity starts a new semantic chunk.",
	)
	submitted = st.form_submit_button("Rank candidates")

if submitted:
	st.session_state.pop("last_result", None)
	st.session_state.pop("chat_history", None)
	if not uploaded_files or not job_description.strip():
		st.error("Choose at least one resume and enter a job description first.")
	else:
		try:
			with st.spinner("Sending resumes to the API and ranking candidates..."):
				files = [
					("files", (item.name, item.getvalue(), item.type))
					for item in uploaded_files
				]
				response = httpx.post(
					f"{API_BASE_URL}/rank",
					files=files,
					data={
						"job_description": job_description,
						"top_n": str(int(top_n)),
						"model_name": model_name,
						"similarity_threshold": str(similarity_threshold),
					},
					timeout=600,
				)
				response.raise_for_status()
				batch_id = response.json()["batch_id"]
				result_response = httpx.get(
					f"{API_BASE_URL}/rank/{batch_id}", timeout=30
				)
				result_response.raise_for_status()
				api_result = result_response.json()

			candidates = [_candidate_from_api(item) for item in api_result["results"]]
			st.session_state["last_result"] = {
				"batch_id": batch_id,
				"candidates": candidates,
				"job_description": api_result["job_description"],
				"job_embedding": np.asarray(api_result["job_embedding"]),
				"top_n": int(top_n),
				"ranking_method": api_result["ranking_method"],
				"notice": api_result["notice"],
			}
			st.session_state["chat_history"] = []
			for error in api_result["errors"]:
				st.warning(f"Skipped {error['filename']}: {error['message']}")
			if candidates:
				st.success(
					f"Ranked {len(candidates)} candidate(s) using "
					f"{api_result['ranking_method']}."
				)
				if api_result["notice"]:
					st.info(api_result["notice"])
			else:
				st.error("None of the uploaded resumes could be processed.")
		except httpx.HTTPStatusError as error:
			detail = error.response.text
			try:
				detail = error.response.json().get("detail", detail)
			except ValueError:
				pass
			st.error(f"The API returned an error: {detail}")
		except httpx.RequestError as error:
			st.error(
				f"Could not reach the API at {API_BASE_URL}. Start it with "
				"`uvicorn api:app --reload` and try again."
			)

result = st.session_state.get("last_result")
if result and result["candidates"]:
	candidates = result["candidates"]
	visible_candidates = candidates[:min(result["top_n"], len(candidates))]
	best_candidate = candidates[0]
	st.success(
		f"Top candidate: {best_candidate['candidate_code']} — "
		f"{best_candidate['filename']} (score: {best_candidate['resume_score']:.2f})"
	)
	st.caption(
		"Candidates are ranked by cosine similarity between the job description "
		"and resume chunks. This is not a hiring decision."
	)
	ranking_rows = [
		{
			"Rank": candidate["rank"],
			"Candidate ID": candidate["candidate_code"],
			"Candidate": candidate["filename"],
			"Score": candidate["resume_score"],
			"Cosine similarity": candidate["similarity_score"],
			"Score basis": candidate["score_basis"],
		}
		for candidate in visible_candidates
	]
	st.dataframe(pd.DataFrame(ranking_rows), use_container_width=True, hide_index=True)
	if result["top_n"] > len(candidates):
		st.caption(f"Showing all {len(candidates)} successfully processed candidate(s).")

	candidate_options = {
		f"{candidate['candidate_code']} | Rank {candidate['rank']}: "
		f"{candidate['filename']}": candidate
		for candidate in visible_candidates
	}
	selected_label = st.selectbox("Candidate details", list(candidate_options))
	selected_candidate = candidate_options[selected_label]
	st.caption(
		f"Candidate ID: {selected_candidate['candidate_id']} | "
		f"JSON: {selected_candidate['json_path']} | "
		f"{len(selected_candidate['chunks'])} semantic chunks"
	)
	with st.expander("Extracted resume text"):
		st.text_area(
			"Extracted text",
			selected_candidate["extracted_text"],
			height=240,
			key=f"resume_text_{selected_candidate['resume_id']}",
		)

	chunks = selected_candidate["chunks"]
	embeddings = selected_candidate["embeddings"]
	st.subheader(f"Chunk matches for {selected_candidate['filename']}")
	st.write(f"{len(chunks)} chunks | {embeddings.shape[1]} dimensions per embedding")
	ranked_rows = [
		{
			"Rank": rank + 1,
			"Cosine similarity": float(score),
			"Resume chunk": chunks[chunk_index],
		}
		for rank, (chunk_index, score) in enumerate(selected_candidate["ranked_chunks"][:10])
	]
	st.dataframe(pd.DataFrame(ranked_rows), use_container_width=True, hide_index=True)

	st.subheader("Ask about this screening")
	for chat_message in st.session_state.get("chat_history", []):
		with st.chat_message(chat_message["role"]):
			st.markdown(chat_message["content"])

	question = st.chat_input(
		"Ask about a candidate, evidence, requirements, or compare candidates",
		key=f"screening_chat_{result['batch_id']}",
	)
	if question:
		history = st.session_state.setdefault("chat_history", [])
		history.append({"role": "user", "content": question})
		try:
			with st.spinner("Retrieving resume evidence and asking the chatbot..."):
				chat_response = httpx.post(
					f"{API_BASE_URL}/chat/{result['batch_id']}",
					json={
						"message": question,
						"candidate_id": selected_candidate["candidate_id"],
					},
					timeout=600,
				)
				chat_response.raise_for_status()
				chat_data = chat_response.json()
			answer = chat_data["answer"]
			history.append({"role": "assistant", "content": answer})
			if chat_data["sources"]:
				source_lines = [
					f"- {source['candidate_code'] or source['candidate_id']} — "
					f"{source['filename']} — `{source['chunk_id']}`: "
					f"{source['text'][:300]}"
					for source in chat_data["sources"]
				]
				history.append(
					{
						"role": "assistant",
						"content": "**Retrieved sources**\n" + "\n".join(source_lines),
					}
				)
			st.rerun()
		except httpx.HTTPStatusError as error:
			try:
				detail = error.response.json().get("detail", error.response.text)
			except ValueError:
				detail = error.response.text
			st.error(f"Chat request failed: {detail}")
		except httpx.RequestError as error:
			st.error(f"Could not reach the API: {error}")

	
	