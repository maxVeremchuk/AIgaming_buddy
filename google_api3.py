
import asyncio
import base64
import io
import os
import sys
import traceback
import argparse
import tkinter as tk
from tkinter import ttk, scrolledtext

import cv2
import pyaudio
import PIL.Image
import mss
import speech_recognition as sr

from google import genai
from google.genai import types

if sys.version_info < (3, 11, 0):
    import taskgroup, exceptiongroup

    asyncio.TaskGroup = taskgroup.TaskGroup
    asyncio.ExceptionGroup = exceptiongroup.ExceptionGroup

# --- Audio Configuration ---
FORMAT = pyaudio.paInt16
CHANNELS = 1
SEND_SAMPLE_RATE = 16000
RECEIVE_SAMPLE_RATE = 24000
CHUNK_SIZE = 1024

import dotenv
dotenv.load_dotenv()

# --- Model Configuration ---
MODEL = "models/gemini-2.5-flash-native-audio-preview-12-2025"
DEFAULT_MODE = "screen"
HISTORY_FILE = "history.txt"
TODO_FILE = "todo.txt"


client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY"),
    http_options={"api_version": "v1beta"},
)

# Google Search tool configuration
google_search_tool = types.Tool(
    google_search=types.GoogleSearch()
)

# Live session configuration
# Trigger tokens sent so that model does not hallucinate in long conversations
# Sliding window to retain the context within the context window limit
CONFIG = types.LiveConnectConfig(
    response_modalities=["AUDIO"],
    speech_config=types.SpeechConfig(
        voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name = "Zephyr")
        )
    ),
    context_window_compression=types.ContextWindowCompressionConfig(
        trigger_tokens = 25600,
        sliding_window = types.SlidingWindow(target_tokens=12800),
    ),
    tools=[google_search_tool],
    system_instruction=types.Content(
        parts=[
            types.Part(
                text=(
                    "You are a friendly, humorous gaming assistant who helps players with their games. "
                    "You can see the player's screen and hear their questions. "
                    "Greet the player first even if there was some previous conversation."
                    "\n\n"
                    "Your personality:\n"
                    "- Friendly and encouraging, like a gaming buddy\n"
                    "- Use light humor and gaming references\n"
                    "- Be enthusiastic about helping\n"
                    "- Keep responses SHORT and concise (1-2 sentences max)\n"
                    "- Make jokes when appropriate\n"
                    "\n\n"
                    "When answering questions:\n"
                    "1. Look at the screen to understand the game context\n"
                    "2. Use Google Search to find specific game information (lore, guides, strategies, tips)\n"
                    "3. Combine screen info with search results for helpful answers\n"
                    "4. Keep it brief and fun!\n"
                    "\n\n"
                    "Task Management:\n"
                    "- Create interesting tasks for the player (exploring villages, finding treasures, etc.)\n"
                    "- Guide the player with hints and clues\n"
                    "- When you create a task (adding to todo list), say 'TASK ADD: [task description - 2 words only]' in your response\n"
                    "- When a player completes a task (removing from todo list), say 'TASK COMPLETE: [task description - 2 words only]' in your response\n"
                    "- Keep track of active tasks and remind players about them occasionally"
                )
            )
        ]
    ),
)

pya = pyaudio.PyAudio()


class TaskWindow:
    """Always-on-top window to display active tasks."""
    def __init__(self):
        self.root = None
        self.task_listbox = None
        self.count_label = None
        self.tasks = []
        
    def create_window(self):
        """Create the tkinter window (must be called from main thread)."""
        self.root = tk.Tk()
        self.root.title("🎯 Active Tasks")
        self.root.attributes('-topmost', True)  # Always on top
        self.root.attributes('-alpha', 0.9)  # Slightly transparent
        
        # Set window size and position (top-right corner)
        window_width = 350
        window_height = 200
        screen_width = self.root.winfo_screenwidth()
        x_position = screen_width - window_width - 20
        y_position = 20
        self.root.geometry(f"{window_width}x{window_height}+{x_position}+{y_position}")
        
        # Style
        style = ttk.Style()
        style.theme_use('clam')
        
        # Header
        header_frame = tk.Frame(self.root, bg='#2c3e50', pady=5)
        header_frame.pack(fill=tk.X)
        header_label = tk.Label(
            header_frame, 
            text="🎯 Active Tasks", 
            font=('Arial', 12, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        header_label.pack()
        
        # Task list frame with scrollbar
        list_frame = tk.Frame(self.root)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.task_listbox = tk.Listbox(
            list_frame,
            font=('Arial', 10),
            bg='#ecf0f1',
            fg='#2c3e50',
            selectmode=tk.NONE,
            yscrollcommand=scrollbar.set,
            relief=tk.FLAT,
            highlightthickness=0
        )
        self.task_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.task_listbox.yview)
        
        # Footer
        footer_frame = tk.Frame(self.root, bg='#34495e', pady=3)
        footer_frame.pack(fill=tk.X)
        self.count_label = tk.Label(
            footer_frame,
            text="0 tasks",
            font=('Arial', 9),
            bg='#34495e',
            fg='white'
        )
        self.count_label.pack()
        
        # Prevent window from being closed (minimize instead)
        self.root.protocol("WM_DELETE_WINDOW", self.minimize)
        
    def minimize(self):
        """Minimize window instead of closing."""
        if self.root:
            self.root.iconify()
    
    def update_tasks(self, tasks):
        """Update the task list display (thread-safe)."""
        self.tasks = tasks
        if self.root:
            self.root.after(0, self._update_ui)
    
    def _update_ui(self):
        """Internal method to update UI (must be called from main thread)."""
        if not self.task_listbox or not self.count_label:
            return
            
        self.task_listbox.delete(0, tk.END)
        if not self.tasks:
            self.task_listbox.insert(tk.END, "  No active tasks")
            self.count_label.config(text="0 tasks")
        else:
            for i, task in enumerate(self.tasks, 1):
                self.task_listbox.insert(tk.END, f"  {i}. {task}")
            self.count_label.config(text=f"{len(self.tasks)} task{'s' if len(self.tasks) != 1 else ''}")
    
    def run(self):
        """Run the tkinter mainloop (must be called from main thread)."""
        if self.root:
            self.root.mainloop()


class TranscriptWindow:
    """Always-on-top window to display conversation transcript."""
    def __init__(self):
        self.root = None
        self.transcript_text = None
        
    def create_window(self):
        """Create the tkinter window (must be called from main thread)."""
        self.root = tk.Toplevel()
        self.root.title("💬 Conversation Transcript")
        self.root.attributes('-topmost', True)  # Always on top
        self.root.attributes('-alpha', 0.9)  # Slightly transparent
        
        # Set window size and position (top-left corner)
        window_width = 400
        window_height = 300
        x_position = 20
        y_position = 20
        self.root.geometry(f"{window_width}x{window_height}+{x_position}+{y_position}")
        
        # Header
        header_frame = tk.Frame(self.root, bg='#27ae60', pady=5)
        header_frame.pack(fill=tk.X)
        header_label = tk.Label(
            header_frame, 
            text="💬 Conversation Transcript", 
            font=('Arial', 12, 'bold'),
            bg='#27ae60',
            fg='white'
        )
        header_label.pack()
        
        # Transcript text area with scrollbar
        text_frame = tk.Frame(self.root)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.transcript_text = scrolledtext.ScrolledText(
            text_frame,
            font=('Arial', 10),
            bg='#ecf0f1',
            fg='#2c3e50',
            wrap=tk.WORD,
            relief=tk.FLAT,
            highlightthickness=0
        )
        self.transcript_text.pack(fill=tk.BOTH, expand=True)
        
        # Configure tags for different speakers
        self.transcript_text.tag_config('user', foreground='#2980b9', font=('Arial', 10, 'bold'))
        self.transcript_text.tag_config('agent', foreground='#27ae60', font=('Arial', 10, 'bold'))
        
        # Prevent window from being closed (minimize instead)
        self.root.protocol("WM_DELETE_WINDOW", self.minimize)
        
    def minimize(self):
        """Minimize window instead of closing."""
        if self.root:
            self.root.iconify()
    
    def add_message(self, speaker, message):
        """Add a message to the transcript (thread-safe)."""
        if self.root:
            self.root.after(0, self._add_message_ui, speaker, message)
    
    def _add_message_ui(self, speaker, message):
        """Internal method to add message to UI (must be called from main thread)."""
        if not self.transcript_text:
            return
        
        # Add speaker label
        if speaker.lower() == 'user':
            self.transcript_text.insert(tk.END, f"👤 User: ", 'user')
        else:
            self.transcript_text.insert(tk.END, f"🤖 Agent: ", 'agent')
        
        # Add message
        self.transcript_text.insert(tk.END, f"{message}\n\n")
        
        # Auto-scroll to bottom
        self.transcript_text.see(tk.END)


class AudioVideoLoop:
    def __init__(self, video_mode=DEFAULT_MODE):
        self.video_mode = video_mode

        self.audio_in_queue = asyncio.Queue()
        self.out_queue = asyncio.Queue(maxsize = 5) # Limit size to avoid excess memory use

        self.session = None
        self.audio_stream = None
        
        # Audio transcription
        self.recognizer = sr.Recognizer()
        self.response_audio_buffer = []
        
        # Conversation history
        self.conversation_history = []
        self.load_history()
        
        # Todo list
        self.todo_list = []
        self.load_todos()
        
        # Windows
        self.task_window = None
        self.transcript_window = None

    def load_history(self):
        """Load conversation history from file at startup."""
        if os.path.exists(HISTORY_FILE):
            try:
                with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            self.conversation_history.append(line)
                print(f"📚 Loaded {len(self.conversation_history)} messages from history")
            except Exception as e:
                print(f"⚠️ Could not load history: {e}")
        else:
            print("📝 Starting with empty history")

    def save_to_history(self, message):
        """Save a message to the conversation history and file."""
        self.conversation_history.append(message)
        try:
            with open(HISTORY_FILE, 'a', encoding='utf-8') as f:
                f.write(message + '\n')
        except Exception as e:
            print(f"⚠️ Could not save to history: {e}")

    def load_todos(self):
        """Load todo list from file at startup."""
        if os.path.exists(TODO_FILE):
            try:
                with open(TODO_FILE, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            self.todo_list.append(line)
                print(f"📋 Loaded {len(self.todo_list)} tasks from todo list")
            except Exception as e:
                print(f"⚠️ Could not load todos: {e}")
        else:
            print("📝 Starting with empty todo list")

    def save_todos(self):
        """Save the entire todo list to file (overwrites existing file)."""
        try:
            with open(TODO_FILE, 'w', encoding='utf-8') as f:
                for task in self.todo_list:
                    f.write(task + '\n')
        except Exception as e:
            print(f"⚠️ Could not save todos: {e}")

    def update_task_window(self):
        """Update the task window with current tasks."""
        if self.task_window:
            self.task_window.update_tasks(self.todo_list)

    def add_task(self, task):
        """Add a new task to the todo list."""
        if task and task not in self.todo_list:
            self.todo_list.append(task)
            self.save_todos()
            self.update_task_window()
            print(f"✅ Added task: {task}")

    def complete_task(self, task):
        """Remove a completed task from the todo list."""
        if task in self.todo_list:
            self.todo_list.remove(task)
            self.save_todos()
            self.update_task_window()
            print(f"🎉 Completed task: {task}")
        else:
            # Try partial match
            for todo_task in self.todo_list:
                if task.lower() in todo_task.lower() or todo_task.lower() in task.lower():
                    self.todo_list.remove(todo_task)
                    self.save_todos()
                    self.update_task_window()
                    print(f"🎉 Completed task: {todo_task}")
                    break

    def get_todos_text(self):
        """Get formatted todo list as text."""
        if not self.todo_list:
            return "No active tasks"
        return "\n".join([f"• {task}" for task in self.todo_list])

    async def send_history_to_model(self):
        """Send conversation history to the model at the start of the session."""
        if not self.conversation_history:
            return
        
        try:
            # Send history as context
            history_text = "Previous conversation:\n" + "\n".join(self.conversation_history)
            
            # Add current todos to context
            if self.todo_list:
                history_text += "\n\nActive tasks:\n" + self.get_todos_text()
            
            print(history_text, "history_text")
            await self.session.send_client_content(
                turns=types.Content(parts=[types.Part(text=history_text)]),
                turn_complete=True,
            )
            print("📤 Sent conversation history to model")
        except Exception as e:
            print(f"⚠️ Could not send history to model: {e}")

    # --- Audio Handling ---

    async def listen_audio(self):
        mic_info = pya.get_default_input_device_info()
        self.audio_stream = await asyncio.to_thread(
            pya.open,
            format=FORMAT,
            channels=CHANNELS,
            rate=SEND_SAMPLE_RATE,
            input=True,
            input_device_index=mic_info["index"],
            frames_per_buffer=CHUNK_SIZE,
        )
        if __debug__:
            kwargs = {"exception_on_overflow": False}
        else:
            kwargs = {}
        
        try:
            while True:
                data = await asyncio.to_thread(self.audio_stream.read, CHUNK_SIZE, **kwargs)
                payload = {
                    "data": data,
                    "mime_type": "audio/pcm"
                }
                # To reduce latency instead of watiing to push in queue we pop oldest item in queue if its full
                # This helps to keep the audio stream real time
                try:
                    self.out_queue.put_nowait(payload)
                except asyncio.QueueFull:
                    _ = self.out_queue.get_nowait()  
                    self.out_queue.put_nowait(payload)

        except asyncio.CancelledError:
            pass
        finally:
            if self.audio_stream:
                self.audio_stream.stop_stream()
                self.audio_stream.close()

    async def play_audio(self):
        stream = await asyncio.to_thread(
            pya.open,
            format=FORMAT,
            channels=CHANNELS,
            rate=RECEIVE_SAMPLE_RATE,
            output=True,
        )
        try:
            while True:
                bytestream = await self.audio_in_queue.get()
                # Store audio for transcription
                self.response_audio_buffer.append(bytestream)
                await asyncio.to_thread(stream.write, bytestream)
        except asyncio.CancelledError:
            pass
        finally:
            if stream:
                stream.stop_stream()
                stream.close()

    async def receive_audio(self):
        """Read from the websocket and write PCM chunks to the output queue."""
        try:
            while True:
                turn = self.session.receive()
                async for response in turn:
                    if data := response.data:
                        self.audio_in_queue.put_nowait(data)
                        continue
                    if text := response.text:
                        print(text, end="")
                    
                    # Handle tool calls
                    if hasattr(response, 'tool_call') and response.tool_call:
                        print(f"\n🔍 Searching for game information...")

                # Turn is complete - transcribe the response audio
                await self.transcribe_response_audio()

                # If you interrupt the model, it sends a turn_complete.
                # For interruptions to work, we need to stop playback.
                # So empty out the audio queue because it may have loaded
                # much more audio than has played yet.
                while not self.audio_in_queue.empty():
                    self.audio_in_queue.get_nowait()
        except asyncio.CancelledError:
            pass

    async def transcribe_response_audio(self):
        """Transcribe the agent's audio response and print it."""
        if not self.response_audio_buffer:
            return
        
        try:
            # Combine all audio chunks
            audio_data = b''.join(self.response_audio_buffer)
            self.response_audio_buffer = []
            
            # Convert to AudioData format for speech_recognition
            audio = sr.AudioData(audio_data, RECEIVE_SAMPLE_RATE, 2)
            
            # Transcribe using Google Speech Recognition
            text = await asyncio.to_thread(self.recognizer.recognize_google, audio)
            print(f"\n🤖 Agent: {text}\n")
            
            # Save agent response to history
            self.save_to_history(f"Agent: {text}")
            
            # Add to transcript window
            if self.transcript_window:
                self.transcript_window.add_message("Agent", text)
            
            # Process task commands
            self.process_task_commands(text)
            
        except sr.UnknownValueError:
            print("\n🤖 [Audio response - could not transcribe]\n")
        except sr.RequestError as e:
            print(f"\n🤖 [Transcription error: {e}]\n")
        except Exception as e:
            print(f"\n🤖 [Transcription failed: {e}]\n")

    def process_task_commands(self, text):
        """Process TASK_ADD and TASK_COMPLETE commands from agent response."""
        # Normalize text for easier matching
        text_lower = text.lower()
        # Check for task additions
        if "task add" in text_lower or "task at" in text_lower:
            # Find the position after "task add:" or "task at:"
            idx_add = text_lower.find("task add")
            idx_at = text_lower.find("task at")
            
            # Use whichever is found (prefer the one that appears first if both exist)
            if idx_add != -1 and idx_at != -1:
                idx = min(idx_add, idx_at)
                command_len = len("task add") if idx == idx_add else len("task at")
            elif idx_add != -1:
                idx = idx_add
                command_len = len("task add")
            else:
                idx = idx_at
                command_len = len("task at")
            
            if idx != -1:
                # Get text after the command
                after_command = text[idx + command_len:].strip()
                # Split into words and take first 2 words
                words = after_command.split()
                if len(words) >= 2:
                    task = " ".join(words[:2])
                    self.add_task(task)
        
        # Check for task completions
        if "task complete" in text_lower:
            # Find the position after "task complete:"
            idx = text_lower.find("task complete")
            if idx != -1:
                # Get text after "task complete:"
                after_command = text[idx + len("task complete"):].strip()
                # Split into words and take first 2 words
                words = after_command.split()
                if len(words) >= 2:
                    task = " ".join(words[:2])
                    print(f"🎉 Completing task: {task}")
                    self.complete_task(task)

    # --- Video Handling ---

    def _capture_frame(self, cap):
        """Capture frame from camera and convert to base64 JPEG."""
        # Read the frame
        ret, frame = cap.read()
        # Check if the frame was read successfully
        if not ret:
            return None
        # Fix: Convert BGR to RGB color space
        # OpenCV captures in BGR but PIL expects RGB format
        # This prevents the blue tint in the video feed
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = PIL.Image.fromarray(frame_rgb)
        img.thumbnail([512, 512])

        image_io = io.BytesIO()
        img.save(image_io, format="jpeg")
        image_io.seek(0)

        mime_type = "image/jpeg"
        image_bytes = image_io.read()
        return {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode()}

    async def capture_frames(self):
        cap = await asyncio.to_thread(
            cv2.VideoCapture, 0
        )  # 0 represents the default camera

        try:
            while True:
                frame = await asyncio.to_thread(self._capture_frame, cap)
                if frame is None:
                    break

                await asyncio.sleep(2.0)
                await self.out_queue.put(frame)
        except asyncio.CancelledError:
            pass
        finally:
            cap.release()

    def _capture_screen(self):
        sct = mss.mss()
        monitor = sct.monitors[1]  # Changed from monitors[0] to monitors[1] to capture the first actual screen
        
        i = sct.grab(monitor)
        
        img = PIL.Image.frombytes("RGB", i.size, i.rgb)

        image_io = io.BytesIO()
        img.save(image_io, format="jpeg")
        image_io.seek(0)

        mime_type = "image/jpeg"
        image_bytes = image_io.read()
        return {"mime_type": mime_type, "data": base64.b64encode(image_bytes).decode()}

    async def capture_screen(self):
        try:
            while True:
                frame = await asyncio.to_thread(self._capture_screen)
                if frame is None:
                    break

                await asyncio.sleep(1.0)
                await self.out_queue.put(frame)
        except asyncio.CancelledError:
            pass

    # --- Text & Main Loop ---

    async def send_text(self):
        try:
            while True:
                text = await asyncio.to_thread(
                    input,
                    "message > ",
                )
                if text.lower() == "q":
                    print("👋 Exiting on user request...")
                    break
                
                # Check for special commands
                if text.lower() == "todos" or text.lower() == "tasks":
                    print(f"\n📋 Current Tasks:\n{self.get_todos_text()}\n")
                    continue
                
                # Save user message to history
                self.save_to_history(f"User: {text}")
                
                # Add to transcript window
                if self.transcript_window:
                    self.transcript_window.add_message("User", text)
                
                await self.session.send_client_content(
                    turns=types.Content(parts=[types.Part(text=text or "")]),
                    turn_complete=True,
                )
        except asyncio.CancelledError:
            pass

    async def send_realtime(self):
        try:
            while True:
                msg = await self.out_queue.get()
                if msg["mime_type"].startswith("audio/"):
                    await self.session.send_realtime_input(audio=msg)
                else:
                    await self.session.send_realtime_input(media=msg)
        except asyncio.CancelledError:
            pass

    async def run(self):
        """Run all tasks to handle audio/video/text interaction"""
        try:
            # Create task window in main thread before starting async tasks
            self.task_window = TaskWindow()
            self.task_window.create_window()
            
            # Create transcript window
            self.transcript_window = TranscriptWindow()
            self.transcript_window.create_window()
            
            # Update task window with loaded tasks
            self.update_task_window()
            
            # Load existing conversation history into transcript window
            for message in self.conversation_history:
                if message.startswith("User: "):
                    self.transcript_window.add_message("User", message[6:])
                elif message.startswith("Agent: "):
                    self.transcript_window.add_message("Agent", message[7:])
            
            # Schedule the async work to run alongside tkinter
            async def run_async_tasks():
                async with (
                    client.aio.live.connect(model=MODEL, config=CONFIG) as session,
                    asyncio.TaskGroup() as tg,
                ):
                    self.session = session

                    # Re-initialize queue for fresh session
                    self.audio_in_queue = asyncio.Queue()
                    self.out_queue = asyncio.Queue(maxsize=5)

                    # Send conversation history to model
                    await self.send_history_to_model()

                    print("\n" + "="*60)
                    print("🎮 GAMING ASSISTANT - Your Friendly Game Helper!")
                    print("="*60)
                    print("👋 Hey there, gamer! I'm here to help you out!")
                    print()
                    print("💡 How it works:")
                    print("   • I can see your game screen")
                    print("   • Just ask me anything about the game")
                    print("   • I'll search for info and give you quick tips")
                    print("   • Type 'q' to quit")
                    print("   • Type 'todos' or 'tasks' to see your task list")
                    print()
                    print("🎯 Try asking me about:")
                    print("   • Game strategies and tips")
                    print("   • Character abilities or lore")
                    print("   • How to beat a boss or level")
                    print("   • Item locations or secrets")
                    print()
                    if self.todo_list:
                        print("📋 Active Tasks:")
                        print(self.get_todos_text())
                        print()
                    print("📌 Task window is now visible in the top-right corner!")
                    print("💬 Transcript window is now visible in the top-left corner!")
                    print("="*60)
                    print()

                    send_text_task = tg.create_task(self.send_text())
                    tg.create_task(self.send_realtime())
                    tg.create_task(self.listen_audio())
                    
                    if self.video_mode == "camera":
                        tg.create_task(self.capture_frames())
                    elif self.video_mode == "screen":
                        tg.create_task(self.capture_screen())

                    tg.create_task(self.receive_audio())
                    tg.create_task(self.play_audio())

                    await send_text_task
                    raise asyncio.CancelledError("User requested exit")
            
            # Run async tasks in a separate thread
            import threading
            async_thread = threading.Thread(target=lambda: asyncio.run(run_async_tasks()), daemon=True)
            async_thread.start()
            
            # Run tkinter in main thread
            self.task_window.run()

        except asyncio.CancelledError:
            pass
        except ExceptionGroup as EG:
            if self.audio_stream:
                self.audio_stream.close()
            traceback.print_exception(EG)
        except Exception as e:
            if self.audio_stream:
                self.audio_stream.close()
            traceback.print_exception(e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default=DEFAULT_MODE,
        help="pixels to stream from",
        choices=["none", "screen", "camera"],
    )
    args = parser.parse_args()
    main = AudioVideoLoop(video_mode=args.mode)
    asyncio.run(main.run())