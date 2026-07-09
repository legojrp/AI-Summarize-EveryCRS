import os
import time
import json
from flask import Flask, Response, render_template_string
import feedparser
import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from upstash_redis import Redis

app = Flask(__name__)

# --- Configuration ---
SOURCE_RSS_URL = "https://www.everycrsreport.com/rss.xml"
MAX_ITEMS = 1

# Rate Limit Thresholds
MAX_PER_MINUTE = 4
MAX_PER_DAY = 19

# Initialize Clients
client = genai.Client()

# Connects automatically using KV_REST_API_URL and KV_REST_API_TOKEN on Vercel
redis_client = Redis(
    url=os.environ["KV_REST_API_URL"], 
    token=os.environ["KV_REST_API_TOKEN"]
)

# --- Rate Limiter Logic ---

def is_rate_limited() -> bool:
    """
    Checks and increments minute and daily trackers in Redis.
    Returns True if hitting Gemini would exceed safety limits (4/min, 19/day).
    """
    current_time = int(time.time())
    minute_window = current_time // 60
    day_window = current_time // 86400

    minute_key = f"gemini:limit:min:{minute_window}"
    day_key = f"gemini:limit:day:{day_window}"

    # Use Redis pipeline to run commands atomically
    pipe = redis_client.pipeline()
    pipe.incr(minute_key)
    pipe.expire(minute_key, 60) # Automatically clean up after a minute
    pipe.incr(day_key)
    pipe.expire(day_key, 86400) # Automatically clean up after a day
    
    min_count, _, day_count, _ = pipe.execute()

    # If this request pushes us over the safety margins, flag it as limited
    if min_count > MAX_PER_MINUTE or day_count > MAX_PER_DAY:
        # Rollback the counter so failed/blocked attempts don't penalize the day quota
        redis_client.decr(minute_key)
        redis_client.decr(day_key)
        return True

    return False

# --- Modular Functionality ---

def fetch_source_feed(url: str) -> list:
    try:
        feed = feedparser.parse(url)
        return feed.entries
    except Exception as e:
        app.logger.error(f"Error fetching source feed: {e}")
        return []


def extract_article_content(article_url: str) -> str:
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(article_url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        main_content = soup.find('main') or soup.find('article') or soup.body
        if main_content:
            return main_content.get_text(separator=' ', strip=True)
        return soup.get_text(separator=' ', strip=True)
    except Exception as e:
        app.logger.error(f"Error scraping article at {article_url}: {e}")
        return ""


def summarize_with_gemini(text: str) -> str:
    if not text or len(text.strip()) < 100:
        return "<p>Could not retrieve sufficient text content to generate a summary.</p>"
        
    # Enforce Gemini Rate Limiting Check before sending request
    if is_rate_limited():
        app.logger.warning("Gemini API call blocked: Approaching rate limits.")
        return "<p>[Rate Limit Protected] Summary temporarily unavailable to safeguard API quota.</p>"

    try:
        prompt = f"""
            You are an expert legal journalist and public policy analyst specializing in Congressional Research Service (CRS) reports. 

            Your task is to rewrite and condense the following CRS report into a highly precise, 300 to 500-word legislative news report suitable for an RSS feed description.

            ### Editorial Style & Structure Rules:
            - **Journalistic Format:** Structure the output like a professional news briefing. Instead of a few long, dense blocks, break the text into smaller, punchy paragraphs (typically 2-4 sentences each) that flow chronologically from the breaking development to the broader policy impact.
            - **DO NOT USE MARKDOWN:** Do not use asterisks (*), hashtags (#), or markdown lists.
            - **HTML Paragraphs Only:** Use ONLY standard `<p>...</p>` tags to separate paragraphs. Do not use `<br />` tags.
            - **No Duplicate Titles:** Do not include a title, headline, or introduction. Start immediately with the first paragraph of the news report.

            ### Content Requirements:
            1. **Length:** The final output MUST be between 300 and 500 words.
            2. **The Lede & Background:** Begin with the core development or recent litigation context, transitioning smoothly into the fundamental statutory or legal framework (e.g., the Johnson Amendment and relevant precedents like Regan v. Taxation With Representation).
            3. **Core Legal Conflict:** Detail the specific legal mechanisms, court rulings, jurisdictional bars (like the Tax Anti-Injunction Act), and ongoing appeals. 
            4. **Balanced Policy Debate:** Clearly articulate the competing viewpoints, noting the potential upsides, downsides, policy inconsistencies, or counterarguments raised by opposing factions.
            5. **Congressional & Regulatory Outlook:** Conclude with the upcoming legislative pathways, administrative guidance, or statutory choices facing lawmakers. Preserve exact technical terminology and critical citations throughout.
            6. **Eliminate Fluff:** Strip out repetitive administrative jargon, historical over-explanation, and introductory filler.

            ---
            **Source Text:**
            {text[:25000]}
            """

        response = client.models.generate_content(
            model='gemini-3.1-flash-lite',
            contents=prompt
        )
        return response.text.strip()
    except Exception as e:
        app.logger.error(f"Gemini API error: {e}")
        return "<p>Error occurred while generating summary via Gemini API.</p>"

    
def update_summary_cache(entries: list):
    """
    Saves and reads summary history to/from Redis using explicit JSON serialization.
    """
    # Fetch and manually deserialize the cached items string
    raw_cache = redis_client.get("rss_summary_cache")
    cached_items = json.loads(raw_cache) if raw_cache else []
    
    existing_links = {item['link'] for item in cached_items}
    
    new_items_to_process = []
    for entry in reversed(entries[:MAX_ITEMS]):
        link = getattr(entry, 'link', '')
        if link and link not in existing_links:
            new_items_to_process.append(entry)
            
    if not new_items_to_process:
        return

    for entry in new_items_to_process:
        title = getattr(entry, 'title', 'Untitled CRS Report')
        link = getattr(entry, 'link', '')
        pub_date = getattr(entry, 'published', getattr(entry, 'updated', 'No Date Provided'))
        
        article_text = extract_article_content(link)
        ai_summary = summarize_with_gemini(article_text)
        
        new_cached_item = {
            'title': title,
            'link': link,
            'summary': ai_summary,
            'pubDate': pub_date
        }
        
        # Prepend new item
        cached_items.insert(0, new_cached_item)
        
    # Trim cache to keep feed length clean
    cached_items = cached_items[:10] 
    
    # Manually serialize before sending back to Redis
    redis_client.set("rss_summary_cache", json.dumps(cached_items))


def generate_rss_xml(items: list) -> str:
    rss_template = """<?xml version="1.0" encoding="UTF-8" ?>
        <rss version="2.0">
        <channel>
            <title>EveryCRSReport - AI Summarized Feed</title>
            <link>https://www.everycrsreport.com/</link>
            <description>Latest Congressional Research Service reports summarized by Gemini</description>
            <language>en-us</language>
            {% for item in items %}
            <item>
                <title>{{ item.title | e }}</title>
                <link>{{ item.link | e }}</link>
                <description><![CDATA[{{ item.summary | safe }}]]></description>
                <pubDate>{{ item.pubDate | e }}</pubDate>
                <guid>{{ item.link | e }}</guid>
            </item>
            {% endfor %}
        </channel>
        </rss>"""
    return render_template_string(rss_template, items=items)


# --- Flask Route ---

@app.route('/rss', methods=['GET'])
def rss_feed_endpoint():
    source_entries = fetch_source_feed(SOURCE_RSS_URL)
    
    if source_entries:
        update_summary_cache(source_entries)
        
    # Safely fetch and deserialize before template injection
    raw_cache = redis_client.get("rss_summary_cache")
    current_cache = json.loads(raw_cache) if raw_cache else []
    
    xml_output = generate_rss_xml(current_cache)
    return Response(xml_output, mimetype='application/xml')


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5003, debug=True)