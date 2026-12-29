// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction;

// The writer's steps as a program for devices: the same solver run once over the operations of a program (ProgramArithmetic),
// for one block, so a device writes the bytes the CPU does.
internal static class ProgramWriter
{
    /// <summary>
    /// The program that stores one block of the plan's type, or null when it would be longer than <paramref name="most"/>
    /// instructions.
    /// </summary>
    public static BlockProgram? Make(BlockPlan plan, WriterSearch search, int most)
    {
        plan = plan.Single ?? plan;
        try
        {
            // Given up long past the limit while it is made: what nothing reads is dropped only from the finished program.
            var program = BlockProgram.EncoderWithin(plan.Values, plan.Bytes, builder => Words(builder, plan, search), (int)Math.Min(int.MaxValue, 4L * most));
            return program.Instructions.Length <= most ? program : null;
        }
        catch (ProgramTooLongException)
        {
            return null;
        }
    }

    private static BlockValue[] Words(BlockBuilder builder, BlockPlan plan, in WriterSearch search)
    {
        var work = new BlockWork<ProgramReal, ProgramWhole>(plan, new ProgramReal[BlockWork<ProgramReal, ProgramWhole>.Reals(plan, weighted: false)],
            new GroupFacts<ProgramReal>[plan.Groups.Length], new ProgramWhole[BlockWork<ProgramReal, ProgramWhole>.Wholes(plan)], weighted: false);
        for (int i = 0; i < plan.Values; i++)
        {
            work.X[i] = new(builder.Value(plan.Order[i]));
        }

        new BlockSolver<ProgramReal, ProgramWhole>(plan).Solve(work, search);
        var words = new BlockValue[plan.Words];
        for (int word = 0; word < words.Length; word++)
        {
            var bits = ProgramWhole.Of(0);
            foreach (ref readonly var move in plan.Moves.AsSpan(plan.WordMoves[word]..plan.WordMoves[word + 1]))
            {
                var code = work.Codes[move.Row];
                bits |= (move.Mask == -1 ? code : (code >> move.From) & ProgramWhole.Of(move.Mask)) << move.To;
            }

            words[word] = bits.In(builder);
        }

        return words;
    }
}
