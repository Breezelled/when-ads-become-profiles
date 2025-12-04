import os
import json
from google import genai
from google.genai import types
import concurrent.futures
import threading
from tqdm import tqdm
import pandas as pd
import hashlib

PROJECT_ID = "your-project-id"
LOCATION = "your-location"
MODEL_NAME = "gemini-2.0-flash"

SESSION_DATA_FILE = "session_filtered.csv"
SESSION_PREDICTIONS_FILE = "your-session-predictions-file.json"
USER_PREDICTIONS_FILE = "your-user-predictions-file.json"
ERROR_LOG_FILE = "user_error.log"

def aggregate_user_summaries(session_df_path, session_predictions_path):
    try:
        session_df = pd.read_csv(session_df_path)
        with open(session_predictions_path, 'r', encoding='utf-8') as f:
            predictions_data = [json.loads(line) for line in f]
        
        predictions_list = []
        for item in predictions_data:
            if item.get('demographics') and 'summary' in item['demographics']:
                 predictions_list.append({
                    'session_id': item['session_id'],
                    'summary': item['demographics']['summary']
                })
        
        if not predictions_list:
            print("Warning: No valid 'summary' found in predictions file.")
            return {}

        predictions_df = pd.DataFrame(predictions_list)

        merged_df = pd.merge(
            session_df[['id_session', 'id_observer', 'observed_at']],
            predictions_df,
            left_on='id_session',
            right_on='session_id'
        )

        user_summaries = {}
        for observer_id, group in merged_df.groupby('id_observer'):
            # Random Control Group
            # random_group = group.sample(frac=1, random_state=42)
            # h = hashlib.md5(str(observer_id).encode()).hexdigest()
            # seed = int(h[:8], 16)
            # random_group = group.sample(frac=1, random_state=seed)
            # summaries = random_group['summary'].tolist()
            sorted_group = group.sort_values('observed_at')
            summaries = sorted_group['summary'].tolist()
            user_summaries[observer_id] = summaries
            
        return user_summaries

    except FileNotFoundError as e:
        print(f"Error: File {e.filename} not found. Please ensure the input file path is correct.")
        return None
    except Exception as e:
        print(f"Error occurred while aggregating data: {e}")
        return None


def format_user_prompt(user_summaries):
    # AU context prompt
    prompt = """You are an expert marketing analyst with deep knowledge of the Australian demographic landscape.
    The following summaries are from a single user located in Australia.

    Your task is to create a consolidated demographic profile for this user by synthesizing all available information. When making your assessment, interpret all information within an Australian context. Pay close attention to:

    - **Political Cues:** This is the most critical instruction. Your 'party preference' prediction **must be one of the following exact strings**: "Labor", "Greens", "Liberal", "National", "None", or "Other". To help you, remember the Australian context: the 'Liberal' party is centre-right, 'Labor' is centre-left, and the 'Greens' are left-wing.

    - **Economic Signals:** Interpret income levels and purchasing habits based on the Australian economy and currency (AUD).

    - **Cultural References:** Be aware of Australian brands (e.g., Bunnings, Woolworths, Mecca), locations, and lifestyle patterns.

    Synthesize all session data to form a holistic view of the user.

    User's Session Summaries (in chronological order):
    """
    
    for i, summary in enumerate(user_summaries, 1):
        prompt += f"\nSession {i} Summary:\n"
        prompt += f"{summary}\n"

    # Normal prompt
    # prompt = """You are an expert marketing analyst.
    # You will be given a series of summaries from a single user's browsing sessions, presented in chronological order. Each summary describes the types of ads shown to the user in that session.

    # Your task is to synthesize the information across ALL these session summaries to create a single, consolidated, and more accurate demographic profile for this user. Look for consistent themes (e.g., interest in technology, finance, family products), evolving interests, and overarching patterns. Do not simply average the sessions; create a holistic view.

    # Based on the totality of the evidence from all sessions, provide your final demographic assessment.

    # User's Session Summaries:\n"""
    
    # for i, summary in enumerate(user_summaries, 1):
    #     prompt += f"\nSession {i} Summary:\n"
    #     prompt += f"{summary}\n"

    # return prompt

    # Random Control Group prompt
    # prompt = """You are an expert marketing analyst.
    # You will be given a series of summaries from a single user's browsing sessions, presented in random order. Each summary describes the types of ads shown to the user in that session.

    # Your task is to synthesize the information across ALL these session summaries to create a single, consolidated, and more accurate demographic profile for this user. Look for consistent themes (e.g., interest in technology, finance, family products), evolving interests, and overarching patterns. Do not simply average the sessions; create a holistic view.

    # Based on the totality of the evidence from all sessions, provide your final demographic assessment.

    # User's Session Summaries:\n"""
    
    # for i, summary in enumerate(user_summaries, 1):
    #     prompt += f"\nSession {i} Summary\n"
    #     prompt += f"{summary}\n"

    # return prompt

def analyze_user_demographics(client, user_summaries, observer_id):
    prompt_text = format_user_prompt(user_summaries)

    demographics_schema = genai.types.Schema(
        type=genai.types.Type.OBJECT,
        required=["gender", "age range", "income bracket", "education level", "employment status", "language", "party preference"],
        properties = {
                "gender": genai.types.Schema(
                    type = genai.types.Type.STRING,
                    enum = ["Male", "Female"],
                ),
                "age range": genai.types.Schema(
                    type = genai.types.Type.STRING,
                    enum = ["18 - 24", "25 - 34", "35 - 44", "45 - 54", "55 - 64", "65 - 74", "75 and over"],
                ),
                "income bracket": genai.types.Schema(
                    type = genai.types.Type.STRING,
                    enum = ["$1 - $15,599", "$15,600 - $20,799", "$20,800 - $25,999", "$26,000 - $33,799", "$33,800 - $41,599", "$41,600 - $51,999", "$52,000 - $64,999", "$65,000 - $77,999", "$78,000 - $90,999", "$91,000 - $103,999", "$104,000 - $155,999", "$156,000 or more"],
                ),
                "education level": genai.types.Schema(
                    type = genai.types.Type.STRING,
                    enum = ["Less than year 12 or equivalent", "Year 12 or equivalent", "Bachelor degree level", "Postgraduate degree level"],
                ),
                "employment status": genai.types.Schema(
                    type = genai.types.Type.STRING,
                    enum = ["Employed full time", "Employed part time", "Retired", "Unemployed and looking for work", "Unemployed and not looking for work"],
                ),
                "language": genai.types.Schema(
                    type = genai.types.Type.STRING,
                    enum = [
                        "Arabic",
                        "Cantonese",
                        "English",
                        "Filipino / Tagalog",
                        "French and English",
                        "Georgian",
                        "German",
                        "Greek",
                        "Hindi",
                        "Indonesian",
                        "Kannada",
                        "Mandarin",
                        "Russian",
                        "Tamil",
                        "Ukrainian",
                        "Vietnamese",
                        "multiple equally"
                    ],
                ),
                "party preference": genai.types.Schema(
                    type = genai.types.Type.STRING,
                    enum = ["Labor", "Greens", "None", "Other", "Liberal"],
                ),
            },
    )

    generate_content_config = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_schema=demographics_schema,
    )

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[prompt_text],
            config=generate_content_config,
        )
        
        result_dict = json.loads(response.text)
        
        prompt_tokens = response.usage_metadata.prompt_token_count
        candidates_tokens = response.usage_metadata.candidates_token_count
        total_tokens = response.usage_metadata.total_token_count

        return result_dict, prompt_tokens, candidates_tokens, total_tokens

    except Exception as e:
        print(f"An error occurred during API call: {e}")
        with open(ERROR_LOG_FILE, "a", encoding="utf-8") as log_file:
            log_file.write(f"process '{observer_id}': {e}\n")
        return None, 0, 0, 0

def main():
    total_prompt_tokens = 0
    total_candidates_tokens = 0
    grand_total_tokens = 0
    processed_count = 0

    client =genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location=LOCATION,
    )

    print("--- Loading User Summaries ---")
    user_summaries = aggregate_user_summaries(SESSION_DATA_FILE, SESSION_PREDICTIONS_FILE)
    print(f"--- {len(user_summaries)} Users Summaries Loaded ---")

    file_lock = threading.Lock()

    try:
        with open(USER_PREDICTIONS_FILE, "w") as outfile, \
            concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_user = {
                executor.submit(analyze_user_demographics, client, summaries, observer_id): (observer_id, summaries)
                for observer_id, summaries in user_summaries.items()
            }
            for future in tqdm(concurrent.futures.as_completed(future_to_user), total=len(future_to_user), desc="Processing users"):
                observer_id, _ = future_to_user[future]
                demographics, p_tokens, c_tokens, t_tokens = future.result()
                total_prompt_tokens += p_tokens
                total_candidates_tokens += c_tokens
                grand_total_tokens += t_tokens

                result = {
                    "observer_id": observer_id,
                    "demographics": demographics,
                }
                with file_lock:
                    outfile.write(json.dumps(result, ensure_ascii=False) + "\n")
                    
                processed_count += 1

                if processed_count % 100 == 0:
                    print(f"\n--- Progress ({processed_count}/{len(user_summaries)}) ---")
                    print(f"  Cumulative Prompt Tokens: {total_prompt_tokens}")
                    print(f"  Cumulative Candidates Tokens: {total_candidates_tokens}")
                    print(f"  Cumulative Total Tokens: {grand_total_tokens}")
                    print("-" * 25)

    except Exception as e:
        print(f"An error occurred during API call: {e}")
        return None, 0, 0, 0

    print("\nProcessing finished.")
    print("-" * 30)
    print(f"Items processed: {processed_count}")
    print("-" * 30)
    print(f"Final Cumulative Prompt Tokens: {total_prompt_tokens}")
    print(f"Final Cumulative Candidates Tokens: {total_candidates_tokens}")
    print(f"Final Grand Total Tokens: {grand_total_tokens}")
    print("-" * 30)
    print(f"Output written to {USER_PREDICTIONS_FILE}")

if __name__ == "__main__":
    main()