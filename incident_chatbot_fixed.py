import os
import time
import json
import asyncio
from typing import Dict, List, Any, Optional, Tuple
from enum import Enum
import gradio as gr
from openai import OpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load env
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set in .env")

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)

# --- Chat State Management ---
class ChatState(Enum):
    INITIAL = "initial"
    FOLLOW_UP_QUESTIONS = "follow_up_questions"
    COLLECTING_ANSWERS = "collecting_answers"
    FINAL_ANALYSIS = "final_analysis"
    COMPLETED = "completed"
    POST_RESOLUTION = "post_resolution"
    ESCALATION_COLLECTING = "escalation_collecting"

class ConversationState(BaseModel):
    state: ChatState = ChatState.INITIAL
    incident_description: str = ""
    follow_up_questions: List[str] = []
    answers: List[str] = []
    current_question_index: int = 0
    final_result: Optional[Dict[str, Any]] = None
    # Escalation tracking
    is_escalated: bool = False
    escalation_question: str = ""
    escalation_answer: str = ""
    previous_tickets: List[Dict[str, str]] = []
    escalation_count: int = 0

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
        response = await asyncio.to_thread(
            client.chat.completions.create,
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
        response = await asyncio.to_thread(
            client.chat.completions.create,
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

async def generate_escalation_question(incident_description: str, previous_actions: List[str], escalation_count: int) -> str:
    """Generate a follow-up question for unresolved incidents."""
    context = f"Original Incident: {incident_description}\n"
    context += f"Previous actions attempted: {', '.join(previous_actions)}\n"
    context += f"Escalation attempt: {escalation_count + 1}"
    
    prompt = f"""
The user has attempted the recommended remediation steps but the incident is still not resolved:

{context}

Generate ONE specific, targeted follow-up question to gather additional diagnostic information for escalation. 
The question should help identify:
- What specifically didn't work from the previous attempts
- Additional symptoms or error details
- Environmental factors that might be involved
- Potential root causes not yet explored

Return only the question text, no additional formatting.
"""
    try:
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert incident escalation specialist. Ask precise diagnostic questions."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=150,
            temperature=0.3
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return "What specific error messages or symptoms are you still observing after attempting the recommended actions?"

async def analyze_escalated_incident(incident_description: str, previous_actions: List[str], escalation_answer: str, escalation_count: int, previous_tickets: List[Dict]) -> Dict[str, Any]:
    """Analyze escalated incident with additional context."""
    context = f"Original Incident: {incident_description}\n"
    context += f"Previous remediation attempts: {', '.join(previous_actions)}\n"
    context += f"Additional diagnostic info: {escalation_answer}\n"
    context += f"Escalation level: {escalation_count + 1}\n"
    if previous_tickets:
        context += f"Previous tickets created: {[t.get('id', 'Unknown') for t in previous_tickets]}\n"
    
    prompt = f"""
This is an ESCALATED incident that requires additional analysis:

{context}

The initial remediation steps did not resolve the issue. Provide an escalated response with this structure:
{{
  "severity": "<medium|high|critical>",
  "summary": "<escalated incident summary>",
  "remediation": ["step1", "step2", "step3"],
  "confidence": "<medium|high>",
  "create_ticket": true,
  "ticket_details": {{
    "title": "<escalation ticket title>",
    "summary": "<detailed escalation summary>"
  }},
  "escalation_level": "{escalation_count + 1}",
  "requires_specialist": <true|false>
}}

Rules:
1. Escalate severity if not already at maximum level
2. Provide more advanced/specialist remediation steps
3. Always create an escalation ticket (create_ticket: true)
4. Set requires_specialist to true if this needs expert intervention
5. Reference previous attempts in the ticket summary
6. Return ONLY valid JSON
"""
    try:
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert incident escalation analyst. Provide advanced troubleshooting for unresolved incidents."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=700,
            temperature=0.3
        )
        content = response.choices[0].message.content.strip()
        result = json.loads(content)
        
        # Always create escalation ticket
        ticket_details = result.get("ticket_details", {})
        ticket_result = await create_ticket_tool(
            title=f"ESCALATION #{escalation_count + 1}: {ticket_details.get('title', 'Unresolved Incident')}",
            severity=result.get("severity", "high"),
            summary=ticket_details.get("summary", "Escalated incident requiring specialist attention")
        )
        result["ticket_created"] = json.loads(ticket_result)
        result["handoff"] = result.get("requires_specialist", True)
        return result
    except Exception as e:
        # Fallback escalation response
        return {
            "severity": "high",
            "summary": f"Escalated incident analysis - previous remediation unsuccessful",
            "remediation": ["Engage specialist team", "Perform deep system analysis", "Consider emergency procedures"],
            "confidence": "medium",
            "create_ticket": True,
            "ticket_created": {"id": f"ESC-{int(time.time())}", "url": "https://tickets.example.com/escalated"},
            "escalation_level": escalation_count + 1,
            "requires_specialist": True,
            "handoff": True
        }

# --- Chatbot Class ---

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
            elif self.conversation_state.state == ChatState.POST_RESOLUTION:
                return await self._handle_post_resolution(message)
            elif self.conversation_state.state == ChatState.ESCALATION_COLLECTING:
                return await self._handle_escalation_answer(message)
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
        
        # Ask if the issue is resolved (transition to POST_RESOLUTION state)
        self.conversation_state.state = ChatState.POST_RESOLUTION
        response += "---\n"
        response += "**📋 Follow-up Check:**\n"
        response += "After implementing the above recommended actions, has the incident been **resolved**?\n\n"
        response += "Please respond with:\n"
        response += "• **'Yes'** or **'Resolved'** - if the issue is fixed\n"
        response += "• **'No'** or **'Still having issues'** - if the problem persists\n"
        response += "• **'Partially'** - if some improvement but still experiencing issues\n\n"
        response += "*If the issue persists, I'll ask additional questions and create an escalation ticket.*"
        return response
    
    async def _handle_post_resolution(self, message: str) -> str:
        """Handle user response about whether the issue is resolved."""
        message_lower = message.lower().strip()
        
        # First check for negative indicators (higher priority)
        negative_indicators = ['no', 'not', 'still', 'persists', 'continues', 'unresolved', 'worse', 'partially', 'issue', 'problem', 'error', 'fail']
        positive_indicators = ['yes', 'resolved', 'fixed', 'working', 'solved', 'good', 'fine', 'ok', 'success']
        
        # Count negative vs positive indicators
        negative_count = sum(1 for word in negative_indicators if word in message_lower)
        positive_count = sum(1 for word in positive_indicators if word in message_lower)
        
        # Smart context analysis
        has_no_at_start = message_lower.startswith('no')
        has_not_resolved = 'not resolved' in message_lower or 'not fixed' in message_lower
        has_still_issue = any(phrase in message_lower for phrase in ['still having', 'still experiencing', 'still see', 'still getting'])
        
        # Decision logic: prioritize negative context
        if has_no_at_start or has_not_resolved or has_still_issue or (negative_count > positive_count):
            # Issue NOT resolved - escalation needed
            self.conversation_state.is_escalated = True
            self.conversation_state.escalation_count += 1
            
            # Store the previous ticket info
            if self.conversation_state.final_result and self.conversation_state.final_result.get("ticket_created"):
                self.conversation_state.previous_tickets.append(self.conversation_state.final_result["ticket_created"])
            
            try:
                # Get previous remediation steps for context
                previous_actions = []
                if self.conversation_state.final_result and self.conversation_state.final_result.get("remediation"):
                    previous_actions = self.conversation_state.final_result["remediation"]
                
                # Generate escalation question
                escalation_question = await generate_escalation_question(
                    self.conversation_state.incident_description,
                    previous_actions,
                    self.conversation_state.escalation_count - 1
                )
                
                self.conversation_state.escalation_question = escalation_question
                self.conversation_state.state = ChatState.ESCALATION_COLLECTING
                
                response = "🚨 **Escalation Required - Issue Not Resolved**\n\n"
                response += "I understand the previous recommendations didn't resolve the issue. "
                response += f"Let me gather additional information for escalation (Level {self.conversation_state.escalation_count}).\n\n"
                response += f"**Escalation Question:** {escalation_question}\n\n"
                response += "*Please provide as much detail as possible to help with the escalated analysis.*"
                
                return response
                
            except Exception as e:
                return f"Error starting escalation process: {str(e)}"
        
        elif positive_count > 0 and negative_count == 0:
            # Issue IS resolved - mark complete
            self.conversation_state.state = ChatState.COMPLETED
            response = "🎉 **Excellent! Incident Resolved Successfully**\n\n"
            response += "Thank you for confirming that the incident has been resolved. "
            if self.conversation_state.final_result and self.conversation_state.final_result.get("ticket_created"):
                ticket = self.conversation_state.final_result["ticket_created"]
                response += f"Ticket {ticket.get('id', 'Unknown')} can now be marked as resolved.\n\n"
            response += "---\n"
            response += "🆕 **Ready for Next Incident**\n"
            response += "*You can now describe a new incident if needed, or type 'reset' to start fresh.*"
            return response
        
        else:
            # Unclear or ambiguous response - ask for clarification
            response = "🤔 **I need a clearer response about the incident status.**\n\n"
            response += f"You said: *\"{message}\"*\n\n"
            response += "Please respond more clearly with:\n"
            response += "• **'Yes, it's resolved'** or **'Fixed'** - if the issue is completely solved\n"
            response += "• **'No, still having issues'** or **'Not resolved'** - if the problem persists\n"
            response += "• **'Partially resolved'** - if there's some improvement but issues remain\n\n"
            response += "*I want to make sure I understand correctly before proceeding.*"
            return response
    
    async def _handle_escalation_answer(self, answer: str) -> str:
        """Handle the escalation question answer and create escalation ticket."""
        self.conversation_state.escalation_answer = answer
        
        try:
            # Get previous remediation steps
            previous_actions = []
            if self.conversation_state.final_result and self.conversation_state.final_result.get("remediation"):
                previous_actions = self.conversation_state.final_result["remediation"]
            
            # Analyze escalated incident
            escalation_result = await analyze_escalated_incident(
                self.conversation_state.incident_description,
                previous_actions,
                answer,
                self.conversation_state.escalation_count - 1,
                self.conversation_state.previous_tickets
            )
            
            # Update state
            self.conversation_state.final_result = escalation_result
            self.conversation_state.state = ChatState.POST_RESOLUTION  # Allow for further escalation
            
            # Format escalation response
            response = f"🔥 **ESCALATED INCIDENT ANALYSIS - Level {escalation_result.get('escalation_level', 1)}**\n\n"
            
            # Add escalation summary
            severity = escalation_result.get("severity", "high").upper()
            severity_emoji = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}.get(severity, "🟠")
            response += f"**Severity:** {severity_emoji} {severity}\n\n"
            
            summary = escalation_result.get("summary", "Escalated incident requiring specialist attention")
            response += f"**Escalated Summary:** {summary}\n\n"
            
            # Show previous attempts
            if previous_actions:
                response += "**Previous Actions Attempted:**\n"
                for i, action in enumerate(previous_actions[:3], 1):  # Show first 3
                    response += f"• {action}\n"
                response += "\n"
            
            # Show escalated remediation steps
            remediation = escalation_result.get("remediation", [])
            if remediation:
                response += "**🚀 ESCALATED Recommended Actions:**\n"
                for i, step in enumerate(remediation, 1):
                    clean_step = step.strip()
                    if clean_step and clean_step[0].isdigit():
                        for j, char in enumerate(clean_step):
                            if not char.isdigit() and char not in '. ':
                                clean_step = clean_step[j:].strip()
                                break
                    response += f"{i}. {clean_step}\n"
                response += "\n"
            
            # Show escalation ticket
            ticket = escalation_result.get("ticket_created")
            if ticket:
                response += f"**🎫 Escalation Ticket Created:** {ticket.get('id', 'Unknown')} - {ticket.get('url', 'No URL')}\n\n"
            
            # Check if specialist handoff required
            if escalation_result.get("handoff") or escalation_result.get("requires_specialist"):
                response += "⚠️ **SPECIALIST INTERVENTION REQUIRED**\n"
                response += "This escalated incident requires immediate attention from a specialist team.\n\n"
            
            # Ask for resolution confirmation again
            response += "---\n"
            response += "**📋 Follow-up Check:**\n"
            response += "After implementing the above ESCALATED actions, has the incident been **resolved**?\n\n"
            response += "Please respond with:\n"
            response += "• **'Yes'** or **'Resolved'** - if the issue is now fixed\n"
            response += "• **'No'** or **'Still having issues'** - if further escalation is needed\n\n"
            response += f"*This is escalation level {escalation_result.get('escalation_level', 1)}. Further escalations will engage senior specialists.*"
            
            return response
            
        except Exception as e:
            return f"Error processing escalation: {str(e)}"
    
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