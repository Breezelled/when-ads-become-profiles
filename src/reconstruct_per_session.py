import os
import json
from google import genai
from google.genai import types
import concurrent.futures
import threading
from tqdm import tqdm
import pandas as pd
import hashlib
import random

PROJECT_ID = "your-project-id"
LOCATION = "your-location"
MODEL_NAME = "gemini-2.0-flash"

session_df = pd.read_csv("session_filtered.csv")

session_dict = {}
for _, row in session_df.iterrows():
    session_id = row['id_session']
    obs_id = row['id_observation']
    session_dict.setdefault(session_id, []).append(obs_id)

with open("media_filtered.json", "r") as f:
    media_list = [json.loads(line) for line in f]
media_lookup = {media["id_observation"]: media for media in media_list}

media_dict = {}
for session_id, obs_list in session_dict.items():
    valid_ads = [media_lookup[obs_id] for obs_id in obs_list if obs_id in media_lookup]
    if valid_ads:
        # observer_id = obs_list[0]  # first observation id
        # h = hashlib.md5(str(observer_id).encode()).hexdigest()
        # seed = int(h[:8], 16)
        # random.Random(seed).shuffle(valid_ads)
        # media_dict[session_id] = valid_ads
        valid_ads.sort(key=lambda x: int(x['observed_at']))
        media_dict[session_id] = valid_ads

def format_session_prompt(session_ads):

    prompt = """You are an expert marketing analyst.
Below is a list of advertisements shown to a user during a single browsing session. Each ad includes a short caption, its category, its style or communication strategy, and key entities from the ad content and slogans.

Your task is to:
1. Infer the likely demographic profile of the user based on the content, style, and key entities of the ads in this session.
2. Write a short summary (3–5 sentences) describing the types of ads shown to the user during this session. Include the main product categories, communication styles, and any notable patterns or trends in ad delivery behaviour, such as repeated themes, promotional strategies, or target market signals, which can be aggregated across multiple sessions for further analysis. This summary should neutrally describe the ad content and delivery patterns without inferring the user's demographics or preferences.

Ads in this session:\n"""
    
    for i, ad in enumerate(session_ads, 1):
        prompt += f"{i}. Caption: \"{ad.get('caption', 'N/A')}\"\n"
        prompt += f"   Category: {', '.join(ad.get('iab_category_tier_1', []))}\n"
        prompt += f"   Style: {', '.join(ad.get('descriptive_category', []))}\n"
        prompt += f"   Key Entities: {', '.join(ad.get('key_entities_in_images_and_slogan', []))}\n\n"

    return prompt

def analyze_session_demographics(client, session_ads, session_id):
    prompt_text = format_session_prompt(session_ads)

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
                        "Australian Kriol",
                        "Bengali",
                        "Cantonese",
                        "Dutch",
                        "English",
                        "Filipino / Tagalog",
                        "French",
                        "French and English",
                        "Georgian",
                        "German",
                        "Greek",
                        "Hindi",
                        "Hungarian",
                        "Indonesian",
                        "Kannada",
                        "Khmer",
                        "Korean",
                        "Malayalam",
                        "Mandarin",
                        "Persian / Dari / Hazaraghi",
                        "Portuguese",
                        "Punjabi",
                        "Russian",
                        "Spanish",
                        "Tamil",
                        "Telugu",
                        "Thai",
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
        with open("session_error.log", "a", encoding="utf-8") as log_file:
            log_file.write(f"process '{session_id}': {e}\n")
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

    file_lock = threading.Lock()

    try:
        with open("your-session-predictions-file.json", "w") as outfile, \
            concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_session = {
                executor.submit(analyze_session_demographics, client, ads, session_id): (session_id, ads)
                for session_id, ads in media_dict.items()
            }
            for future in tqdm(concurrent.futures.as_completed(future_to_session), total=len(future_to_session), desc="Processing sessions"):
                session_id, ads = future_to_session[future]
                demographics, p_tokens, c_tokens, t_tokens = future.result()
                total_prompt_tokens += p_tokens
                total_candidates_tokens += c_tokens
                grand_total_tokens += t_tokens

                media_ids = [ad.get("media_id") for ad in ads]
                result = {
                    "media_ids": media_ids,
                    "session_id": session_id,
                    "demographics": demographics,
                }
                with file_lock:
                    outfile.write(json.dumps(result, ensure_ascii=False) + "\n")

                print("-" * 30)
                print("Writing result to file")
                print("-" * 30)
                processed_count += 1

                if processed_count % 100 == 0:
                    print(f"\n--- Progress ({processed_count}/{len(media_dict)}) ---")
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
    print("Output written to your-session-predictions-file.json")

if __name__ == "__main__":
    main()