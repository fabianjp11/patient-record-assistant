import { Component, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { HttpErrorResponse } from '@angular/common/http';
import { ChatService } from '../chat.service';

interface Message {
  role: 'user' | 'assistant' | 'error';
  text: string;
  tools?: string[];
}

@Component({
  selector: 'app-chat',
  imports: [FormsModule],
  templateUrl: './chat.html',
  styleUrl: './chat.css',
})
export class Chat {
  private readonly chatService = inject(ChatService);
  protected readonly messages = signal<Message[]>([]);
  protected readonly loading = signal(false);
  protected question = '';   // bound to the input with ngModel

  protected send(): void {
    const question = this.question.trim();
    if (!question || this.loading()) return;

    this.messages.update((list) => [...list, { role: 'user', text: question }]);
    this.question = '';
    this.loading.set(true);

    this.chatService.ask(question).subscribe({
      next: (response) => {
        this.messages.update((list) => [
          ...list,
          { role: 'assistant', text: response.answer, tools: response.tools_used },
        ]);
        this.loading.set(false);
      },
      error: (err: HttpErrorResponse) => {
        this.messages.update((list) => [...list, { role: 'error', text: errorMessage(err) }]);
        this.loading.set(false);
      },
    });
  }

  protected newConversation(): void {
    this.chatService.newConversation();
    this.messages.set([]);
  }
}

function errorMessage(err: HttpErrorResponse): string {
  // The API sends a readable message in detail, but FastAPI's own validation errors send a list.
  const detail: unknown = err.error?.detail;
  return typeof detail === 'string' ? detail : 'Something went wrong. Please try again.';
}
