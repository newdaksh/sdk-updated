import os
import time
import json
import asyncio
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum
import gradio as gr
import openai
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load env
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set in .env")

# Set OpenAI API key
openai.api_key = OPENAI_API_KEY

# --- Chat State Management ---
class ChatState(Enum):
    INITIAL = "initial"
    FOLLOW_UP_QUESTIONS = "follow_up_questions"
    COLLECTING_ANSWERS = "collecting_answers"
    FINAL_ANALYSIS = "final_analysis"
    COMPLETED = "completed"

class ConversationState(BaseModel):
    state: ChatState = ChatState.INITIAL
    incident_description: str = ""
    follow_up_questions: List[str] = []
    answers: List[str] = []
    current_question_index: int = 0
    final_result: Optional[Dict[str, Any]] = None

# --- Simple ticket model (Pydantic for validation) ---
class TicketInput(BaseModel):
    title: str = Field(..., description="The title of the incident ticket")
    severity: str = Field(..., description="Severity", pattern="^(low|medium|high|critical)$")
    summary: str = Field(..., description="A detailed summary of the incident")

# --- Simulated external service to create a ticket ---
async def create_ticket_tool(title: str, severity: str, summary: str) -> str:
    """
    Tool interface: creates a ticket with title, severity, and summary.
    Returns a JSON string with ticket details.
    """
    ticket_input = TicketInput(title=title, severity=severity, summary=summary)
    await asyncio.sleep(0.25)
    ts = int(time.time()) % 100000
    ticket = {
        "id": f"TKT-{ts}",
        "title": ticket_input.title,
        "severity": ticket_input.severity,
        "url": f"https://tickets.example.com/{ts}"
    }
    return json.dumps(ticket)

# --- OpenAI-based Follow-up Questions Generator ---
async def generate_followup_questions(incident_description: str) -> List[str]:
    prompt = f"""
You are an incident analysis expert. Given an incident description, generate 2-3 relevant follow-up questions to gather more information for proper incident response.

Your questions should focus on:
1. Timeline and impact scope
2. Current mitigation attempts
3. System dependencies or user impact

Incident Description: {incident_description}

Return ONLY a JSON array of 2-3 questions in this format:
["Question 1?", "Question 2?", "Question 3?"]

Make questions specific and actionable. Avoid generic questions.
"""
    try:
        response = await openai.ChatCompletion.acreate(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an incident response expert. Always respond with valid JSON arrays only."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=200,
            temperature=0.3
        )
        content = response.choices[0].message.content.strip()
        questions = json.loads(content)
        if isinstance(questions, list) and len(questions) >= 2:
            return questions[:3]
        else:
            return [
                "What is the current error rate and how many users are affected?",
                "Have you attempted any mitigation steps so far?",
                "Are there any recent changes that might be related to this incident?"
            ]
    except Exception:
        return [
            "What is the current impact scope and affected user count?",
            "Have any troubleshooting steps been attempted?",
            "Are there any recent deployments or changes that might be related?"
        ]

# --- Enhanced Incident Analysis with OpenAI ---
async def analyze_incident_with_context(incident_description: str, follow_up_answers: List[str] = None) -> Dict[str, Any]:
    context = f"Incident Description: {incident_description}\n"
    if follow_up_answers:
        context += "\nAdditional Information from Follow-up Questions:\n"
        for i, answer in enumerate(follow_up_answers, 1):
            context += f"{i}. {answer}\n"
    
    prompt = f"""
You are an incident-response expert. Analyze the following incident and additional context:

{context}

Return a JSON object with this exact structure:
{{
  "severity": "<low|medium|high|critical>",
  "summary": "<short summary>",
  "remediation": ["step1", "step2", "step3"],
  "confidence": "<high|medium|low>",
  "create_ticket": <true|false>,
  "ticket_details": {{
    "title": "<short title>",
    "summary": "<ticket summary>"
  }}
}}

Rules:
1. Determine severity: low (minor), medium (moderate), high (significant), critical (severe outage)
2. Provide 3-7 specific remediation steps as plain text WITHOUT numbers (e.g., "Check server logs", "Restart services")
3. Set create_ticket to true if severity is "high" or "critical"
4. Use any additional context to make better decisions
5. Return ONLY valid JSON
"""
    try:
        response = await openai.ChatCompletion.acreate(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert incident response analyst. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=600,
            temperature=0.3
        )
        content = response.choices[0].message.content.strip()
        result = json.loads(content)
        if result.get("create_ticket") and result.get("severity") in ["high", "critical"]:
            ticket_details = result.get("ticket_details", {})
            ticket_result = await create_ticket_tool(
                title=ticket_details.get("title", "Incident Ticket"),
                severity=result.get("severity"),
                summary=ticket_details.get("summary", result.get("summary", "No summary"))
            )
            result["ticket_created"] = json.loads(ticket_result)
        result["handoff"] = result.get("severity") == "critical"
        return result
    except Exception as e:
        return {
            "severity": "medium",
            "summary": f"Analysis failed: {str(e)}",
            "remediation": ["Manual investigation required", "Check system logs", "Contact support team"],
            "confidence": "low",
            "create_ticket": False,
            "handoff": False
        }

# --- Chatbot Class ---
class IncidentChatbot:
    def __init__(self):
        self.conversation_state = ConversationState()
    
    async def process_message(self, message: str, history: List[Tuple[str, str]]) -> str:
        try:
            if self.conversation_state.state == ChatState.INITIAL:
                return await self._handle_initial_incident(message)
            elif self.conversation_state.state == ChatState.COLLECTING_ANSWERS:
                return await self._handle_follow_up_answer(message)
            else:
                return "Sorry, something went wrong with the conversation state. Please start over."
        except Exception as e:
            return f"Error processing your message: {str(e)}"
    
    async def _handle_initial_incident(self, incident_description: str) -> str:
        self.conversation_state.incident_description = incident_description
        try:
            questions = await generate_followup_questions(incident_description)
            self.conversation_state.follow_up_questions = questions
            self.conversation_state.state = ChatState.COLLECTING_ANSWERS
            self.conversation_state.current_question_index = 0
            response = "Thank you for reporting this incident. I need some additional information to provide the best response.\n\n"
            response += f"**Question 1 of {len(questions)}:** {questions[0]}"
            return response
        except Exception:
            return await self._perform_final_analysis()
    
    async def _handle_follow_up_answer(self, answer: str) -> str:
        self.conversation_state.answers.append(answer)
        self.conversation_state.current_question_index += 1
        if self.conversation_state.current_question_index < len(self.conversation_state.follow_up_questions):
            question_num = self.conversation_state.current_question_index + 1
            total_questions = len(self.conversation_state.follow_up_questions)
            next_question = self.conversation_state.follow_up_questions[self.conversation_state.current_question_index]
            return f"**Question {question_num} of {total_questions}:** {next_question}"
        else:
            return await self._perform_final_analysis()
    
    async def _perform_final_analysis(self) -> str:
        self.conversation_state.state = ChatState.FINAL_ANALYSIS
        try:
            result = await analyze_incident_with_context(
                self.conversation_state.incident_description,
                self.conversation_state.answers if self.conversation_state.answers else None
            )
            self.conversation_state.final_result = result
            self.conversation_state.state = ChatState.COMPLETED
            response = self._format_final_response(result)
            return response
        except Exception as e:
            return f"Error during incident analysis: {str(e)}"
    
    def _format_final_response(self, result: Dict[str, Any]) -> str:
        response = "## 🚨 Incident Analysis Complete\n\n"
        severity = result.get("severity", "unknown")
        severity_emoji = {"low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"}
        response += f"**Severity:** {severity_emoji.get(severity, '⚪')} {severity.upper()}\n\n"
        summary = result.get("summary", "No summary provided")
        response += f"**Summary:** {summary}\n\n"
        confidence = result.get("confidence", "medium")
        response += f"**Confidence:** {confidence}\n\n"
        remediation = result.get("remediation", [])
        if remediation:
            response += "**Recommended Actions:**\n"
            for i, step in enumerate(remediation, 1):
                # Clean the step to remove any existing numbering
                clean_step = step.strip()
                # Remove leading numbers and dots/periods from the step
                if clean_step and clean_step[0].isdigit():
                    # Find where the actual content starts after number and punctuation
                    for j, char in enumerate(clean_step):
                        if not char.isdigit() and char not in '. ':
                            clean_step = clean_step[j:].strip()
                            break
                response += f"{i}. {clean_step}\n"
            response += "\n"
        ticket = result.get("ticket_created")
        if ticket:
            response += f"**Ticket Created:** {ticket.get('id', 'Unknown')} - {ticket.get('url', 'No URL')}\n\n"
        if result.get("handoff"):
            response += "⚠️ **CRITICAL INCIDENT - IMMEDIATE HANDOFF REQUIRED**\n"
            response += "This incident requires immediate human intervention. Please contact the on-call engineer.\n\n"
        response += "---\n*Analysis complete. You can start a new incident report by describing another incident.*"
        return response
    
    def reset_conversation(self):
        """Reset the conversation state for a new incident."""
        self.conversation_state = ConversationState()

# --- Gradio Interface ---
def create_gradio_interface():
    """
    Create and configure the Gradio chatbot interface.
    """
    chatbot = IncidentChatbot()
    
    async def chat_function(message, history):
        # Reset the conversation if explicit reset command is used
        if message.lower().strip() in ['reset', 'new incident', 'start over']:
            chatbot.reset_conversation()
            return "Conversation reset. Please describe your incident."
        
        # Reset conversation if history is empty (new session) but process the message
        if not history:
            chatbot.reset_conversation()
        
        response = await chatbot.process_message(message, history)
        return response
    
    # Create the Gradio interface
    demo = gr.ChatInterface(
        chat_function,
        title="🚨 Incident Response Chatbot",
        description="Describe your incident and I'll help you analyze it and determine the appropriate response. I'll ask follow-up questions to gather more information.",
        examples=[
            "Payment gateway returning 502 errors across multiple hosts since 02:14 UTC",
            "Database connection pool exhausted, users unable to login",
            "Memory leak in web server causing high CPU usage and slow response times"
        ]
    )
    
    return demo

# --- Main function ---
if __name__ == "__main__":
    demo = create_gradio_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True
    )